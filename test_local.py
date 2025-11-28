# final_llm_only_compare_with_pick.py — LLM-only comparison with explicit judge pick (verbose)
# - Tools only fetch data (get_claim, get_policy)
# - LLM performs the PASS/DENY decision via prompt (no manual comparator)
# - Automatic prompt-only fallback for models that lack tool/function-calling
# - Judge returns STRICT JSON with: winner_model, reasoning, per_model_notes, pick
# - Verbose transcript printing for thesis-ready logs

from __future__ import annotations

import json
import time
import threading
import _thread
from typing import Any, Dict, Optional, List, Tuple

def _thread_interrupt_main():
    """Helper function to interrupt the main thread."""
    _thread.interrupt_main()

from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode

# ===================== CONFIG =====================
# Define which models support function calling/tools
TOOL_CAPABLE_MODELS = {
    "qwen2.5:3b": True,          # Confirmed working with tools
    "neural-chat:7b": False,     # Does not support tools
    "mistral:7b-instruct": False,# Does not support tools
    "codellama:7b": False,       # Does not support tools
    "llama2:7b": False,          # Does not support tools
}

# Model groups by size/complexity
CANDIDATE_MODELS = [
    "qwen2.5:3b",           # Our reliable model with tool support
    "neural-chat:7b",       # Good for chat/reasoning
    "mistral:7b-instruct",  # Strong instruction following
    "llama2:7b",            # Base model for comparison
]

# Using our reliable model for judging
JUDGE_MODEL = "qwen2.5:3b"

# Timeout settings
MODEL_TIMEOUT = 180  # seconds - 3 minutes per model
JUDGE_TIMEOUT = 120  # seconds - 2 minutes for evaluation

# Ground-truth data used for evaluation and for prompt-only runners
CLAIM = {"name": "Arun Kumar", "age": 36, "policyId": "POL-7788"}
POLICY = {"policyNumber": "POL-7788", "ageMin": 18, "ageMax": 60}
EXPECTED_DECISION = "PASS"
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"
RECURSION_LIMIT = 100

# Force CPU for models that exceed GPU memory
def get_model_options(model_name: str) -> dict:
    """Get model-specific options to handle resource constraints."""
    return {}
VERBOSE = True
TOOL_UNSUPPORTED_MSG = "does not support tools"

USER_TASK = "Check if the claim should PASS or DENY using the policy rules. Return ONLY JSON."

# ===================== SCHEMAS (validate model output only) =====================
class Decision(BaseModel):
    decision: str = Field(pattern=r"^(PASS|DENY)$")
    reason: str

# ===================== VERBOSE HELPERS =====================
def _content(x: BaseMessage | dict) -> str:
    if isinstance(x, dict):
        return str(x.get("content", ""))
    return str(getattr(x, "content", ""))

def _h(t: str):
    if VERBOSE:
        print("\n" + "="*10 + f" {t} " + "="*10 + "\n")

def _transcript(model_tag: str, msgs: List[BaseMessage | dict]):
    if not VERBOSE:
        return
    _h(f"{model_tag} :: TRANSCRIPT")
    for m in msgs:
        role = type(m).__name__ if not isinstance(m, dict) else m.get("role", "")
        print(f"[{role.lower()}]\n{_content(m)}\n")
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            try:
                print("  tool_calls:", json.dumps(m.tool_calls, indent=2))
            except Exception:
                print("  tool_calls:", m.tool_calls)


def safe_parse_json(s: str) -> dict:
    """Attempt to parse JSON from a string that may contain surrounding text.

    Looks for the first '{' and last '}' and tries to parse that substring.
    Raises ValueError if parsing fails.
    """
    if not s:
        raise ValueError("Empty string")
    i = s.find("{")
    j = s.rfind("}")
    if i == -1 or j == -1 or j < i:
        raise ValueError("No JSON object found")
    sub = s[i:j+1]
    return json.loads(sub)

# ===================== TOOL-ENABLED (prompt-driven decision) =====================

def make_prompt_agent_runner(model_tag: str):
    """LangGraph agent that uses tools only to fetch claim/policy, and lets the model decide via prompt."""
    llm = ChatOpenAI(
        model=model_tag,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.0,
        max_tokens=384
    )

    last_claim: Optional[Dict[str, Any]] = None
    last_policy: Optional[Dict[str, Any]] = None

    @tool
    def get_claim() -> Dict[str, Any]:
        """Return the CLAIM object for this demo (name, age, policyId)."""
        nonlocal last_claim
        last_claim = CLAIM
        return last_claim

    @tool
    def get_policy() -> Dict[str, Any]:
        """Return the POLICY object for this demo (policyNumber, ageMin, ageMax)."""
        nonlocal last_policy
        last_policy = POLICY
        return last_policy

    tools = [get_claim, get_policy]
    tool_node = ToolNode(tools)
    llm_with_tools = llm.bind_tools(tools)

    SYSTEM = (
        "You are a claims adjudication assistant using ReAct.\n"
        "Fetch CLAIM and POLICY using tools and then decide PASS or DENY.\n"
        "Rules:\n"
        "- Call get_claim() then get_policy().\n"
        "- Use ONLY tool Observations.\n"
        "- Final message MUST be STRICT JSON only: {\"decision\":\"PASS|DENY\",\"reason\":\"<short>\"}.\n"
    )

    def agent_node(state: MessagesState) -> dict:
        resp = llm_with_tools.invoke([{ "role": "system", "content": SYSTEM }] + state["messages"])
        return {"messages": [resp]}

    def route(state: MessagesState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        if last_claim is None or last_policy is None:
            return "controller"
        c = _content(last).strip()
        return "finalize" if c.startswith("{") else "ask_final"

    def controller_node(state: MessagesState) -> dict:
        if last_claim is None:
            forced = AIMessage(content="", tool_calls=[{"id":"force_get_claim","type":"tool_call","name":"get_claim","args":{}}])
        elif last_policy is None:
            forced = AIMessage(content="", tool_calls=[{"id":"force_get_policy","type":"tool_call","name":"get_policy","args":{}}])
        else:
            forced = AIMessage(content="")
        return {"messages": [forced]}

    def ask_final_node(state: MessagesState) -> dict:
        prompt = "Return ONLY the strict JSON decision now."
        resp = llm.invoke([{ "role": "user", "content": prompt }])
        return {"messages": [resp]}

    def finalize_node(state: MessagesState) -> dict:
        raw = _content(state["messages"][-1])
        try:
            data = safe_parse_json(raw)
            out = Decision(**data).model_dump()
        except Exception:
            out = Decision(decision="DENY", reason="Non-JSON or invalid schema").model_dump()
        return {"messages": [{"role": "assistant", "content": json.dumps(out)}]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("controller", controller_node)
    graph.add_node("ask_final", ask_final_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", route, {
        "tools": "tools",
        "controller": "controller",
        "ask_final": "ask_final",
        "finalize": "finalize",
    })
    graph.add_edge("controller", "tools")
    graph.add_edge("tools", "agent")
    graph.add_edge("ask_final", "finalize")
    graph.add_edge("finalize", END)

    app = graph.compile()

    def run(user_content: str) -> Tuple[Decision | None, List[BaseMessage | dict], float, str]:
        t0 = time.perf_counter()
        err = ""
        try:
            result = app.invoke({"messages": [{"role":"user","content": user_content}]}, config={"recursion_limit": RECURSION_LIMIT})
            messages = result["messages"]
        except Exception as e:
            messages = []
            err = f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
        if VERBOSE:
            _transcript(model_tag, messages)
        for m in reversed(messages):
            c = _content(m).strip()
            if c.startswith("{"):
                try:
                    return Decision(**json.loads(c)), messages, dt, err
                except Exception:
                    break
        return None, messages, dt, err

    return run

# ===================== PROMPT-ONLY FALLBACK =====================
class PromptOnlyRunner:
    def __init__(self, model_tag: str):
        self.model_tag = model_tag
        self.llm = ChatOpenAI(
            model=model_tag,
            api_key=API_KEY,
            base_url=BASE_URL,
            temperature=0.0,
            max_tokens=384,
            request_timeout=180  # Match MODEL_TIMEOUT
        )

    def __call__(self, user_content: str) -> Tuple[Decision | None, List[BaseMessage | dict], float, str]:
        claim = CLAIM
        policy = POLICY
        sys = (
            "You are a claims adjudication model. Decide PASS or DENY based only on the provided CLAIM and POLICY.\n"
            "Return ONLY strict JSON: {\"decision\":\"PASS|DENY\",\"reason\":\"<short>\"}."
        )
        usr = (
            f"CLAIM: {json.dumps(claim)}\n"
            f"POLICY: {json.dumps(policy)}\n"
            f"TASK: {user_content}"
        )
        t0 = time.perf_counter()
        try:
            resp = self.llm.invoke([{"role":"system","content":sys},{"role":"user","content":usr}])
            dt = time.perf_counter() - t0
            if VERBOSE:
                _h(f"{self.model_tag} :: PROMPT-ONLY")
                print("[system]\n" + sys + "\n")
                print("[user]\n" + usr + "\n")
                print("[ai]\n" + _content(resp) + "\n")
            c = _content(resp).strip()
            try:
                # Try to parse JSON even if model included surrounding text
                parsed = safe_parse_json(c)
                return Decision(**parsed), [resp], dt, ""
            except Exception as e:
                return Decision(decision="DENY", reason="Non-JSON or invalid schema"), [resp], dt, f"ParseError: {e}"
        except Exception as e:
            dt = time.perf_counter() - t0
            return None, [], dt, f"{type(e).__name__}: {e}"

# ===================== JUDGE (explicit pick) =====================

def judge_models(judge_tag: str, payload: Dict[str, Any]) -> str:
    try:
        with timeout(JUDGE_TIMEOUT, f"Judge({judge_tag})"):
            judge = ChatOpenAI(
                model=judge_tag,
                api_key=API_KEY,
                base_url=BASE_URL,
                temperature=0.0,
                max_tokens=512,
                request_timeout=120  # Match JUDGE_TIMEOUT
            )
            system = (
                "You are a strict evaluation judge comparing model performance.\n"
                "You are GIVEN the CLAIM and POLICY and the expected (ground-truth) decision computed from them.\n"
                "First, compute the correct decision from the POLICY and CLAIM. Then compare each candidate's JSON decision against that ground truth.\n"
                "Evaluate models on these criteria:\n"
                "1. Correctness: does the model's decision match the expected decision exactly (PASS or DENY) and is the JSON valid?\n"
                "2. Reasoning: quality and relevance of the reason field (short and accurate).\n"
                "3. Efficiency: latency and whether tools were used correctly.\n"
                "4. Robustness: absence of errors and proper adherence to instructions (JSON-only).\n"
                "\n"
                "Return STRICT JSON with exactly these keys (no extra keys):\n"
                '{\n'
                '  "winner_model": "<name>",\n'
                '  "reasoning": "<detailed analysis>",\n'
                '  "per_model_notes": {\n'
                '    "<model1>": "<strengths and weaknesses>",\n'
                '    "<model2>": "<strengths and weaknesses>"\n'
                '  },\n'
                '  "rankings": ["1st_model", "2nd_model", ...],\n'
                '  "pick": "Use <name> because <reason>"\n'
                '}'
            )
            # Provide claim/policy/expected to the judge so it can evaluate correctness
            user = (
                "Task:\n" + payload["task"] + "\n\n" +
                "CLAIM:\n" + json.dumps(payload.get("claim", {}), indent=2) + "\n\n" +
                "POLICY:\n" + json.dumps(payload.get("policy", {}), indent=2) + "\n\n" +
                "EXPECTED_DECISION:\n" + json.dumps(payload.get("expected_decision", "")) + "\n\n" +
                "Candidates:\n" + json.dumps(payload["candidates"], indent=2)
            )
            resp = judge.invoke([{ "role":"system","content":system }, { "role":"user","content":user }])
            c = _content(resp)
            i, j = c.find("{"), c.rfind("}")
            if i != -1 and j != -1:
                return c[i:j+1]
    except TimeoutError as e:
        return json.dumps({
            "winner_model": next(iter(payload["candidates"].keys()), ""),
            "reasoning": f"Judge evaluation timed out after {JUDGE_TIMEOUT}s",
            "per_model_notes": {},
            "rankings": list(payload["candidates"].keys()),
            "pick": "Unable to complete full evaluation due to timeout"
        })
    except Exception as e:
        return json.dumps({
            "winner_model": next(iter(payload["candidates"].keys()), ""),
            "reasoning": f"Judge evaluation failed: {str(e)}",
            "per_model_notes": {},
            "rankings": list(payload["candidates"].keys()),
            "pick": "Unable to complete evaluation due to error"
        })
    user = (
        "Task:\n" + payload["task"] + "\n\n" +
        "Candidates:\n" + json.dumps(payload["candidates"], indent=2)
    )
    resp = judge.invoke([{ "role":"system","content":system }, { "role":"user","content":user }])
    c = _content(resp)
    i, j = c.find("{"), c.rfind("}")
    if i != -1 and j != -1:
        return c[i:j+1]
    first = next(iter(payload["candidates"].keys()), "")
    return json.dumps({
        "winner_model": first,
        "reasoning": "Judge returned non-JSON; defaulting to first candidate",
        "per_model_notes": {},
        "pick": f"Use {first} for this task"
    })

# ===================== MAIN =====================
if __name__ == "__main__":
    import threading
    from contextlib import contextmanager
    
    @contextmanager
    def timeout(seconds, model_name):
        timer = threading.Timer(seconds, _thread_interrupt_main)
        timer.start()
        try:
            yield
        except KeyboardInterrupt:
            raise TimeoutError(f"Model {model_name} timed out after {seconds} seconds")
        finally:
            timer.cancel()
    
    # Initialize runners based on tool support capability
    runners: Dict[str, Any] = {}
    for m in CANDIDATE_MODELS:
        _h(f"INITIALIZING {m}")
        if TOOL_CAPABLE_MODELS.get(m, False):
            try:
                runners[m] = make_prompt_agent_runner(m)
                print(f"✓ Initialized {m} with tool support")
            except Exception as e:
                print(f"✗ Failed to initialize {m} with tools, falling back to prompt-only: {str(e)}")
                runners[m] = PromptOnlyRunner(m)
        else:
            runners[m] = PromptOnlyRunner(m)
            print(f"ℹ Initialized {m} in prompt-only mode (no tool support)")

    results: Dict[str, Dict[str, Any]] = {}
    successful_runs = 0
    total_runs = len(runners)
    
    for m, run in runners.items():
        _h(f"RUN {m}")
        try:
            with timeout(MODEL_TIMEOUT, m):
                decision, transcript, latency_s, error = run(USER_TASK)
                success = bool(decision and not error)
                if success:
                    successful_runs += 1
                
                results[m] = {
                    "decision_json": decision.model_dump() if decision else None,
                    "latency_sec": round(latency_s, 3),
                    "error": error,
                    "transcript_len": len(transcript),
                    "success": success,
                    "used_tools": any(isinstance(msg, ToolMessage) for msg in transcript) if transcript else False
                }
                
                if success:
                    print(f"✓ {m} completed successfully in {round(latency_s, 3)}s")
                else:
                    print(f"✗ {m} failed: {error}")
        except TimeoutError as e:
            print(f"⚠ {m} timed out after {MODEL_TIMEOUT}s")
            results[m] = {
                "decision_json": None,
                "latency_sec": MODEL_TIMEOUT,
                "error": str(e),
                "transcript_len": 0,
                "success": False,
                "used_tools": False
            }
        except Exception as e:
            results[m] = {
                "decision_json": None,
                "latency_sec": 0,
                "error": f"Unexpected error: {str(e)}",
                "transcript_len": 0,
                "success": False,
                "used_tools": False
            }
            print(f"✗ {m} failed with exception: {str(e)}")
    
    _h("EXPERIMENT SUMMARY")
    print(f"Success rate: {successful_runs}/{total_runs} models ({(successful_runs/total_runs)*100:.1f}%)")

    _h("PER-MODEL RESULTS")
    print(json.dumps(results, indent=2))

    # ------------------ Select best model for production ------------------
    def select_best_model(results: Dict[str, Dict[str, Any]], expected: str) -> Tuple[str, Dict[str, float]]:
        """Score models by correctness (highest), latency (lower better) and robustness.

        Returns (best_model_name, scores_dict)
        """
        names = list(results.keys())
        latencies = [results[n].get("latency_sec") or 0 for n in names]
        # Normalize latencies to [0,1] with higher better
        if latencies:
            min_l, max_l = min(latencies), max(latencies)
            denom = (max_l - min_l) if max_l > min_l else 1.0
            latency_scores = {n: 1.0 - ((results[n].get("latency_sec") or 0) - min_l) / denom for n in names}
        else:
            latency_scores = {n: 1.0 for n in names}

        scores: Dict[str, float] = {}
        for n in names:
            r = results[n]
            # correctness: 1.0 if decision matches expected exactly, else 0.0
            try:
                decision = (r.get("decision_json") or {}).get("decision")
            except Exception:
                decision = None
            correctness = 1.0 if decision == expected else 0.0

            # robustness: 1.0 if no error and success True
            robustness = 1.0 if (not r.get("error") and r.get("success")) else 0.0

            # latency score from normalized value
            latency_score = latency_scores.get(n, 0.0)

            # Weighted sum (weights can be tuned)
            w_correctness = 0.7
            w_latency = 0.2
            w_robust = 0.1
            score = w_correctness * correctness + w_latency * latency_score + w_robust * robustness
            scores[n] = round(score, 4)

        # pick best (max score), tie-breaker by lower latency
        best = max(sorted(names), key=lambda x: (scores.get(x, 0.0), - (results[x].get("latency_sec") or 0)))
        return best, scores

    best_model, model_scores = select_best_model(results, EXPECTED_DECISION)
    _h("BEST MODEL (scored)")
    print("Scores:", json.dumps(model_scores, indent=2))
    print(f"Selected best model for production: {best_model}")
    # persist choice so production can read it (user can override)
    try:
        with open("best_model.txt", "w", encoding="utf-8") as f:
            f.write(best_model)
    except Exception:
        pass

    verdict = judge_models(JUDGE_MODEL, {
        "task": USER_TASK,
        "candidates": results,
        "claim": CLAIM,
        "policy": POLICY,
        "expected_decision": EXPECTED_DECISION,
    })
    _h("JUDGE VERDICT (raw)")
    print(verdict)

    try:
        v = json.loads(verdict)
        _h("SUMMARY")
        print(f"Winner: {v.get('winner_model','')}")
        print(f"Pick:   {v.get('pick','')}")
        print(f"Why:    {v.get('reasoning','')}")
    except Exception:
        pass
