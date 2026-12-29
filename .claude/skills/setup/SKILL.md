---
name: setup
description: Guide a new developer through preparing their machine before running Runbook Copilot for the first time. Checks tools, sign-ins, the Python environment, Azure resources and the local .env file. Use when someone is new to the repo, or says "set up my machine" or "first-time setup".
---

Walk the developer through setup one step at a time.
Check each step first, report the result, and only then help with what is missing.
Keep the language plain and short.

## Rules

- Never ask the developer to paste a key, token or connection string into the chat.
- Never read, print or echo the contents of `.env` or any other `.env*` file, including `.env.example` (a hook and a deny rule block it). Get variable names from the table in step 5. Tell the developer to edit `.env` in their own editor.
- Never run a command that prints a key, secret or token. Examples: `az cognitiveservices account keys list`, `az search admin-key show`, `az search query-key list` and `az account get-access-token`.
- Do not install software, create, deploy or delete Azure resources (including deploying `infra/`) without an explicit yes for that action. Show what-if before any deploy.
- Say what a step costs before you run it. Tokens and deployments cost money. The AI Search Free tier does not.
- Interactive logins need the developer's terminal. Tell them to type `! <command>` in the prompt so the output lands in the conversation.
- If a step fails, show the shortest error line that explains it and suggest one fix. Do not retry in a loop.

## Steps

### 1. Check the tools (read-only)

Run each check and show a short table of found and missing tools.

| Tool | Check | Needed for |
|---|---|---|
| uv | `uv --version` | installs Python 3.12 and the dependencies, runs the app, tests and lint |
| Python 3 | `python3 --version` | the secrets hook in `.claude/hooks/` and its tests. The application itself runs on 3.12 under `uv`, whatever `python3` is. |
| Git | `git --version` | version control |
| GitHub CLI | `gh --version` | pull requests |
| Azure CLI | `az --version` | Azure resources, Bicep and sign-in |
| Claude Code | `claude --version` | working on the project |

Docker is needed only for the demo system (`demo_system/`). Check `docker info`. If the daemon is not running, tell the developer to start Docker Desktop. The copilot itself, the unit tests and the retrieval eval do not need Docker. The developer creates `FAULT_ADMIN_TOKEN` in their own terminal (`export FAULT_ADMIN_TOKEN="$(openssl rand -hex 16)"`); never ask them to paste it, and never print it.

For a missing tool, give the install command for the developer's operating system and ask before running it.

### 2. Sign in

- Azure: `az login`, then `az account show`. This prints the subscription and tenant ids into the conversation, so tell the developer first. Ask them to confirm the subscription to use. Do not change the active subscription without asking.
- GitHub: `gh auth status`. If not signed in, suggest `gh auth login`.

### 3. Prepare the Python environment

- The project uses `uv` (`pyproject.toml` and `uv.lock`). Run `uv sync`. It creates `.venv` with Python 3.12 and installs the dependencies. It needs no Azure access and costs nothing.
- Do not use `pip` or another package manager.
- Check with `uv run pytest`. Expect all tests to pass. They use fakes, so they work without Azure or `.env`.

### 4. Check the Azure resources (read-only first)

The app needs three things, all described in `infra/main.bicep`:
- an Azure OpenAI resource with three deployments: the answer model, the judge model and the embedding model. Milestone 1 uses the answer and embedding deployments. The names are in `config/settings.toml`.
- an Azure AI Search service on the Free tier,
- a monthly budget with alerts at 50%, 80% and 100%. A budget only sends alerts. It does not stop spending.

Resource names are not in the repo. They are in `infra/main.local.bicepparam`, which is git-ignored and holds an email address. Ask the developer for the resource group and resource names instead of opening that file. `infra/main.example.bicepparam` shows the shape.

Check read-only with `az`, using names the developer gave you: the resource group, the OpenAI account and its deployments (`az cognitiveservices account deployment list`), and the Search service (`az search service show`, expect `sku: free`).

If something is missing, explain what it is and what it costs. Create it with the Bicep, not by hand:
1. Only if `infra/main.local.bicepparam` does not exist: `cp -n infra/main.example.bicepparam infra/main.local.bicepparam`. Never overwrite an existing one. The developer fills in real values in their editor.
2. `az bicep build --file infra/main.bicep --stdout > /dev/null`.
3. `az deployment group what-if -g <resource-group> --template-file infra/main.bicep --parameters infra/main.local.bicepparam`. Show the changes. `currentCapacity` shown as a delete on the model deployments is known noise.
4. Deploy with `az deployment group create` only after the developer says yes to the what-if.

The resource group must already exist. The Bicep does not create it.
Model deployments cost money per use. Recommend the budget alert before the developer creates them. The Search Free tier costs nothing, but Azure can delete an idle Free service. If it is gone, redeploy and re-run ingestion.

Langfuse is optional and not needed for the first run. If they want traces, point them to "Tracing" in the README. The placeholder values in the template leave tracing off.

### 5. Create the local `.env`

- If `.env` does not exist, copy `.env.example` to `.env` with `cp`. Never overwrite an existing `.env`.
- Never open either file. The four variables are:

| Variable | Where it comes from |
|---|---|
| `AZURE_OPENAI_ENDPOINT` | the OpenAI account's endpoint, shown in the Azure portal |
| `AZURE_OPENAI_API_KEY` | the OpenAI account's keys page in the portal |
| `AZURE_SEARCH_ENDPOINT` | the Search service's URL in the portal |
| `AZURE_SEARCH_API_KEY` | the Search service's admin key in the portal |

- The developer copies the values from the portal into `.env` in their own editor. Endpoints and keys come only from the environment, never from `config/settings.toml`.
- Ask which of the four they have filled in. Do not check the values.
- `CONTENT_SAFETY_ENDPOINT` and `CONTENT_SAFETY_API_KEY` are optional. They are needed only when a shield switch in `[guardrails]` is on, and all are off.
- If `uv` warns about a bad character or line in `.env`, tell them to fix that line in their editor.
- Remind the developer that `.env` is ignored by git.

### 6. Check Claude Code

Ask the developer to confirm these, because only they can see the prompts:
- they trusted the project folder,
- the `superpowers` plugin loads (they can run `/plugin` to check),
- they approved the project MCP server from `.mcp.json` (Microsoft Learn docs search).

### 7. Verify

Run the checks in this order. Stop at the first failure.

1. Free, no Azure: `uv run pytest`, `uv run ruff check .` and `uv run ruff format --check .`.
2. Free, no Azure: `python3 -m unittest discover -s tests -t .` (the secrets hook tests).
3. Costs a little. Ask first. Indexes the 40 documents in `corpus/docs`: `uv run --env-file .env python -m ingestion`. It makes roughly 20 embedding calls, and it is safe to re-run. The report prints the chunk count. It was 281 for the original corpus and changes when documents change.
4. Costs a little. Ask first. Asks 10 questions: `uv run --env-file .env python -m evals.m1_check`. It makes about 20 model calls (2 per question). Expect `auto: 10/10 passed`. The developer reads the answers to judge them. The script only checks the citations.
5. Optional: start the API with `uv run --env-file .env uvicorn api.app:app` and ask one question with `curl` (see "Getting started" in `README.md`). Stop the server afterwards.

If a step fails:
- 503 "Search index not found. Run ingestion first." means run step 3.
- A settings error that names a variable means that variable is missing from `.env`.
- Anything else: show the shortest error line and suggest one fix.

### 8. Summarise

End with three lists: done, still missing, and the next command to run. Keep each list short.
If everything passed, the next step is the README: ask a question through `POST /chat`.
