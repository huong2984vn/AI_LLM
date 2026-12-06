# LLM arm for the MAC/PROTEINS paper

Files
- prompts.jsonl              3,339 prompts (1,113 graphs x 0/2/4 shots), MAC's folds (seed 8971), anonymised classes [A]/[B]
- retrieval_controls.json    retrieval-copy-2, retrieval-copy-4 and 5-NN predictions (no LLM)
- graph_stats.json           the 12 statistics per graph used in the prompts and for retrieval
- build_prompts.py           rebuilds the three files above from the PROTEINS txt files
- llm_classify.py            queries any OpenAI-compatible endpoint, caches answers, resumes if interrupted
- evaluate_llm.py            ACC / weighted F1 / MCC per fold, paired tests, size correlation, LaTeX rows
- baselines_metrics.py, metrics.py   metrics for majority, LR, RF, kNN and copy controls

Option A - free, local (Ollama, needs ~8 GB RAM for an 8B model)
  1. Install Ollama (https://ollama.com), then:  ollama pull llama3:8b
  2. python llm_classify.py --base-url http://localhost:11434/v1 --model llama3:8b
     (about 3,339 short queries; test first with --limit 20)

Option B - OpenAI API
  export OPENAI_API_KEY=sk-...
  python llm_classify.py --base-url https://api.openai.com/v1 --model gpt-4o-mini

Then score everything:
  python evaluate_llm.py            # reads every answers_*.jsonl in this folder
Paste the printed LaTeX rows into Table "tab:llmres" and replace the orange notes.

Notes
- Temperature 0; answers without [A]/[B] count as [A] (majority) and are reported as "invalid".
- Report model version strings and run dates in the paper (Section "Models").
- To run only some settings:  --shots 0 2
