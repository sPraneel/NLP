# Social Media Sentiment and Emotion Analysis Using LLMs

**Course:** NLP Applications, M.Tech. in AIML, S1-26_AIMLCZG519  
**Assignment:** Assignment 1 – PS-2

This Python application analyzes authentic public Twitter posts about United Airlines from a publicly available, openly licensed dataset. It uses a Groq-hosted large language model through an OpenAI-compatible API to classify sentiment, detect dominant emotion, extract themes and evidence, and assign confidence. It produces per-post JSON, an aggregate report, visualizations, and a log of prompts and raw model responses.

## Open dataset and attribution

The input is a sample from the [Twitter US Airline Sentiment dataset on Hugging Face](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment). The dataset card says the tweets were collected in February 2015 for CrowdFlower's Data for Everyone library, and includes 14,640 posts about six U.S. airlines. It is licensed **CC BY-NC-SA 4.0**. The exact source, attribution, license, and sample method are documented in [`data/source.md`](data/source.md).

`data/airline_posts.csv` contains 120 real United Airlines posts selected from that source: 40 source-labeled Negative, 40 Neutral, and 40 Positive posts. The post text was not invented or paraphrased. This is a balanced coursework sample, not a representative estimate of public opinion or of United customer sentiment. The dataset's original crowd sentiment labels are kept only for comparison; the LLM receives each post's cleaned text without the original label.

## Assignment requirements covered

- At least 100 social posts related to one selected brand/service: 120 posts about United Airlines.
- Preprocessing for missing entries, duplicates, URLs, mentions, hashtags, emojis, and unnecessary characters. URLs and @mentions are stripped; control characters and extra whitespace are removed. Hashtags and emojis are retained because they can carry meaning.
- Per-post Positive, Negative, or Neutral sentiment; dominant emotion; topic/theme; evidence; and confidence from 0 to 1.
- Aggregate sentiment and emotion percentages, dominant emotions, recurring themes, emerging topics, key observations, and visualizations.
- Machine-readable JSON, actual model prompts/responses, five representative examples below, and analysis of the complete supplied challenge post.
- Python implementation using a real LLM API. API keys are loaded from environment configuration and are not hardcoded in source files.

## Requirements and setup

- Python 3.9 or newer
- `curl` (used for API requests when available; Python's standard-library HTTP client is the fallback)
- `matplotlib` for charts
- A Groq API key, or a compatible OpenAI-style local LLM endpoint

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The project loads `GROQ_API_KEY` from the local `.env` file. Keep this file private: it is ignored by Git and must not be submitted or included in a source archive. Alternatively, set `GROQ_API_KEY` in your shell. Never place a key in Python source code.

## Run the analysis

From the project directory:

```bash
python3 analyze.py
```

The completed run used Groq model `openai/gpt-oss-20b`. Set `GROQ_MODEL` to another model available to your account if needed. Posts are sent in batches of five; the application waits and retries when Groq returns a rate-limit response.

For a compatible local endpoint, set `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY` in the environment. For example:

```bash
export OPENAI_BASE_URL="http://localhost:11434/v1/chat/completions"
export OPENAI_MODEL="your-json-capable-model"
export OPENAI_API_KEY="local"
python3 analyze.py
```

The model must support JSON-object response formatting. The program checks that the model returns each requested post ID and a valid sentiment class. It asks the model to use context for sarcasm, slang, abbreviations, and emoji, and to lower confidence when the text is ambiguous. Confidence is the model's estimate, not a calibrated probability.

## Generated analysis outputs

`analyze.py` reads `data/airline_posts.csv` and writes:

- `output/post_analysis.json` — one record per post with `post_id`, original and cleaned post text, sentiment, emotion, topic, evidence, confidence, airline, source sentiment, and timestamp.
- `output/aggregate_report.json` — sentiment/emotion counts and percentages, recurring themes with sentiment breakdown, emerging topics, preprocessing counts, mean confidence, agreement with source sentiment labels, and the challenge-task analysis.
- `output/analysis_charts.png` — sentiment distribution, emotion distribution, and frequently discussed themes.
- `output/llm_prompts_and_responses.jsonl` — request prompts and raw responses for every post batch and the challenge task.

## Representative post results

The excerpts below are from the source tweets; the full original texts and LLM outputs are in `data/airline_posts.csv` and `output/post_analysis.json`.

| Tweet ID | Short excerpt | LLM sentiment | Emotion | Topic | Confidence |
| --- | --- | --- | --- | --- | ---: |
| 567734731694157824 | “confirmation number” | Neutral | frustration | confirmation number request | 0.85 |
| 567741700597366784 | “Winners and Losers” | Neutral | uncertainty | MileagePlus program change | 0.80 |
| 567744571124482048 | “copy of Feb's edition” | Neutral | uncertainty | magazine copy request | 0.80 |
| 567756838529208320 | “holding flight” | Positive | gratitude | flight assistance | 0.85 |
| 567772765756080128 | “6 hours waiting” | Negative | frustration | flight delay | 0.90 |

## Aggregate findings from the completed run

Of 120 posts, the LLM classified 52 as Negative (43.3%), 37 as Positive (30.8%), and 31 as Neutral (25.8%). Frustration was the most common emotion (42 posts), followed by uncertainty (17) and joy (16). Recurring themes included flight assistance, flight delays, flight experience, baggage policy, and customer service. The mean model confidence was 0.865. LLM sentiment matched the dataset's original crowd-sourced sentiment label on 94 posts (78.3%); this is a simple agreement measure, not a calibrated model evaluation. See `output/aggregate_report.json` for the full analysis.

## Challenge task

The separate challenge post supplied in the assignment concerns an app update, crashes during payment, and unresponsive support. It is analyzed in `output/aggregate_report.json` and its prompt and raw response are in `output/llm_prompts_and_responses.jsonl`. The LLM returned overall **Negative** sentiment with confidence **0.9**, identifying the cleaner interface as a positive aspect and crashes, payment failures, and unanswered support as negative aspects. The negative issues outweigh the positive interface comment.

## Prayogshala Virtual Lab and submission checklist

The assignment requires that the experiment be conducted on the Prayogshala Virtual Lab and that a screenshot of the portal displaying the student's credentials be attached as proof of access and usage. The analysis in these files was run through the Groq API; it does **not** demonstrate that the work was conducted in Prayogshala. Conduct the required portal activity and attach your own genuine screenshot before submission.

- [x] Python source code and open-source input dataset with attribution
- [x] At least 100 posts analyzed with structured per-post JSON
- [x] Actual LLM prompts/responses, aggregate analysis, and charts
- [x] Five representative posts and the full assignment challenge analyzed
- [ ] Conduct/document the experiment through Prayogshala Virtual Lab
- [ ] Attach the genuine portal screenshot showing student credentials and access/usage
