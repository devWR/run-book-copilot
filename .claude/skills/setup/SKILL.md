---
name: setup
description: Guide a new developer through preparing their machine before running Runbook Copilot for the first time. Checks tools, sign-ins, the Python environment, Azure resources and the local .env file. Use when someone is new to the repo, or says "set up my machine" or "first-time setup".
---

Walk the developer through setup one step at a time.
Check each step first, report the result, and only then help with what is missing.
Keep the language plain and short.

## Rules

- Never ask the developer to paste a key, token or connection string into the chat.
- Never read, print or echo the contents of `.env`. Tell the developer to edit it in their own editor.
- Never run a command that prints a key, secret or token. Examples: `az cognitiveservices account keys list`, `az search admin-key show` and `az account get-access-token`.
- Do not install software or create Azure resources without an explicit yes for that action.
- Say what a step costs before you run it. Tokens and deployments cost money. The AI Search Free tier does not.
- Interactive logins need the developer's terminal. Tell them to type `! <command>` in the prompt so the output lands in the conversation.
- If a step fails, show the shortest error line that explains it and suggest one fix. Do not retry in a loop.

## Steps

### 1. Check the tools (read-only)

Run each check and show a short table of found and missing tools.

| Tool | Check | Needed for |
|---|---|---|
| Python 3.12 | `python3 --version` | the application and the secrets hook in `.claude/hooks/` |
| Git | `git --version` | version control |
| GitHub CLI | `gh --version` | pull requests |
| Azure CLI | `az --version` | Azure resources and sign-in |
| Docker | `docker --version` and `docker info` | the local demo system |
| Claude Code | `claude --version` | working on the project |

For a missing tool, give the install command for the developer's operating system and ask before running it.

### 2. Sign in

- Azure: `az login`, then `az account show`. This prints the subscription and tenant ids into the conversation, so tell the developer first. Ask them to confirm the subscription to use. Do not change the active subscription without asking.
- GitHub: `gh auth status`. If not signed in, suggest `gh auth login`.

### 3. Prepare the Python environment

- Look for `pyproject.toml` in the repo root. If it does not exist, say the project has no Python setup yet and skip this step.
- If it exists, follow what the project declares. A `uv.lock` file means use `uv`. Otherwise create a virtual environment in `.venv` and install the project from `pyproject.toml`.
- Do not choose a package manager that the project does not use.

### 4. Check the Azure resources (read-only first)

Read the names from the project config, not from memory. If the config does not exist yet, ask the developer.
Check with `az` read-only commands that these exist:
- a resource group,
- an Azure OpenAI resource with the three deployments the config names (answer model, judge model, embedding model),
- an Azure AI Search service on the Free tier.

If something is missing, explain what it is and what it costs. Create it only after the developer agrees to that specific resource.
Before the developer creates model deployments, recommend setting an Azure budget alert. A budget only sends alerts. It does not stop spending.

Langfuse: the developer creates a free Cloud project in the browser and copies the keys into `.env` themselves.

### 5. Create the local `.env`

- If `.env.example` exists, copy it to `.env`. Never overwrite an existing `.env`.
- If `.env.example` does not exist, say so and stop this step.
- List the variable names from `.env.example`. Do not open `.env`. Ask the developer which names they have already filled in.
- Remind the developer that `.env` is ignored by git.

### 6. Check Claude Code

Ask the developer to confirm these, because only they can see the prompts:
- they trusted the project folder,
- the `superpowers` plugin loads (they can run `/plugin` to check),
- they approved the project MCP server from `.mcp.json`.

### 7. Verify

- Read the Commands section of `CLAUDE.md`. If it lists a test or smoke-check command, run it and report the result.
- If it lists none, say that no checks exist yet.

### 8. Summarise

End with three lists: done, still missing, and the next command to run. Keep each list short.
