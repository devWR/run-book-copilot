# Infrastructure

`main.bicep` describes the Azure resources Runbook Copilot already uses. They were first created by hand.
The template adopts them: deploying it with the same names changes nothing unless a value differs.

## What it covers

- Azure OpenAI account with three deployments: `gpt-4.1-mini` (answers), `gpt-4o` (judge), `text-embedding-ada-002` (embeddings).
- Azure AI Search, Free tier.
- Optional: Azure AI Content Safety (Prompt Shields), tier F0, Sweden Central. It is not deployed. With `contentSafetyName` empty (the default) the template leaves it out. To create it, set a name that is unique across Azure in `main.local.bicepparam`. The what-if should then show one create for this account.
- The monthly budget of 50 with alerts at 50%, 80% and 100% of actual cost. A budget only alerts; it never stops spending.

Not covered:
- The resource group. Its tags hold organisation metadata that must not be in a public repository.
- Resources the app does not use.
- The Container Apps files (`foundation.bicep`, `apps.bicep`). See "Container Apps runbook" below.

## Parameters

Copy `main.example.bicepparam` to `main.local.bicepparam` and fill in the real names and alert email.
`*.local.bicepparam` is git-ignored. Never commit it, and never put keys in parameters or outputs.

## Rule: what-if first

The resources are live. A property that differs from the live value changes, or can recreate, a resource.
Always run what-if, read every change, and deploy only after the review.

```bash
az bicep build --file infra/main.bicep
az deployment group what-if -g <resource-group> \
  --template-file infra/main.bicep --parameters infra/main.local.bicepparam
# only after the what-if was reviewed and accepted:
az deployment group create -g <resource-group> \
  --template-file infra/main.bicep --parameters infra/main.local.bicepparam
```

## Verifying a deployment

1. `az deployment group create` should end with `provisioningState: Succeeded`.
2. Run what-if again. Only the noise below should remain. Any other change means the template and the live resources still differ.
3. Run the app checks: `uv run --env-file .env python -m evals.m1_check` should still pass.

The first deployment, on 2026-12-27, took 5 seconds and touched 6 resources. Its only real change was the new 50% budget alert. The what-if afterwards showed only `currentCapacity` noise, and `m1_check` passed 10/10.

## Known what-if noise

- `deployments/*: Delete properties.currentCapacity` is a read-only value that the service reports. Nothing changes.
- Two properties carry `#disable-next-line BCP037`. The live resources report them, but the Bicep type definitions do not know them yet. Leaving them out shows up as a delete in what-if.

## Container Apps runbook

Milestone 5c wrote the files below. **Nothing was deployed and no what-if was run.** They are checked only with `az bicep build` and Bicep lint, so treat them as unproven (see "Unverified").

- `foundation.bicep` and `modules/`: log workspace, container registry, Key Vault, one managed identity, the Container Apps environment, and the role assignments (pull images, read secrets).
- `apps.bicep`: eight apps (`lgtm`, `postgres`, `payments`, `orders`, `frontend`, `api`, `mcp-runbook-search`, `mcp-telemetry`) and three manual jobs (`ingestion`, `loadgen`, `fault`), through `modules/containerapp.bicep` and `modules/containerjob.bicep`.
- `scripts/build_images.sh` wraps `az acr build` for the five images.

Run these in order. An app cannot start before its image and secrets exist, which is why there are two entry files.

1. `main.bicep` (OpenAI, Search, budget) is already live.
2. Deploy the foundation:
   ```bash
   cp infra/foundation.example.bicepparam infra/foundation.local.bicepparam   # fill in
   az deployment group what-if -g <rg> --template-file infra/foundation.bicep --parameters infra/foundation.local.bicepparam
   az deployment group create -g <rg> --template-file infra/foundation.bicep --parameters infra/foundation.local.bicepparam
   ```
   Your own account needs the `Key Vault Secrets Officer` role on the vault to set secrets.
3. Set the five secrets and build the images:
   ```bash
   for s in openai-api-key search-api-key fault-admin-token postgres-password orders-database-url; do
     read -rs -p "$s: " v; echo
     az keyvault secret set --vault-name <vault> --name "$s" --value "$v" > /dev/null
   done
   scripts/build_images.sh <registry-name> <image-tag>
   ```
   `orders-database-url` is the whole URL, for example `postgresql+psycopg://postgres:<postgres-password>@postgres:5432/orders`, because Container Apps cannot build a value out of a secret. The prompt keeps values out of shell history. Percent-encode special characters in the password inside the URL.
4. Deploy the apps:
   ```bash
   cp infra/apps.example.bicepparam infra/apps.local.bicepparam   # fill in, allowedIpRanges is required
   az deployment group what-if -g <rg> --template-file infra/apps.bicep --parameters infra/apps.local.bicepparam
   az deployment group create -g <rg> --template-file infra/apps.bicep --parameters infra/apps.local.bicepparam
   ```

5. Optional: Content Safety for the API. After `main.bicep` created the account (set `contentSafetyName` first), read its endpoint from the `contentSafetyEndpoint` output and its key in the portal or with `az cognitiveservices account keys list`. Store the key without echoing it, then set `contentSafetyEndpoint` in `apps.local.bicepparam` and deploy `apps.bicep` again:
   ```bash
   read -rs -p "content-safety-api-key: " v; echo
   az keyvault secret set --vault-name <vault> --name content-safety-api-key --value "$v" > /dev/null
   ```
   With `contentSafetyEndpoint` empty (the default) the API gets neither variable and the secret is not needed, so apps deployed before this step still deploy. Only the API gets them; the MCP servers and jobs do not. Setting the endpoint without the secret stops the API from starting.

Then run the ingestion job once: `az containerapp job start --name ingestion -g <rg>`.

### What you can reach

Only `api` has external ingress, and only from `allowedIpRanges` (an empty list closes it; `0.0.0.0/0` would open it, so never use that), because `/chat` has no authentication. Grafana (it has no login), the demo shop, the faults and both MCP servers are internal to the environment. Showing traces and dashboards happens on the local Compose stack. The agent eval also stays local.

`api` answers from retrieval only. It does not call the MCP servers, so the two MCP apps run but nothing calls them until the agent is added to the API. The HTTP transport has no authentication yet (D40), which is why they stay internal.

### Faults and load

```bash
# Load profile: a Bicep param, so redeploy apps.bicep with loadgenProfile = 'peak' (fault 5 needs it), then
az containerapp job start -g <rg> --name loadgen

# Fault: edit the args in the job's own template and start from that file.
az containerapp job show -g <rg> --name fault --query properties.template -o yaml > fault.yaml
#   set the container args to: [orders, slow_query]     (service, then switch; "none" clears)
az containerapp job start -g <rg> --name fault --yaml fault.yaml
```

The `--args` and `--env-vars` options of the job start command are ignored without `--image`, and `--image` replaces the whole template (command and secret references included), so they are not used here. The `--yaml` start is unverified.

Switch names are in `demo_system/faults.json`. The `fault` job posts to the internal `/admin/fault` route with the token from Key Vault. It does not use `run_fault`, which restarts the load generator through `docker compose`. The load generator stops itself after 15 minutes.

### Cost

Defaults are `minReplicas 0` and `maxReplicas 1` for `payments`, `orders`, `frontend`, the API and the MCP apps. `lgtm` and `postgres` default to 1 (`stateMinReplicas`), because they hold their data in memory: if Postgres restarted empty while `orders` kept running, `orders` would not re-create its tables and every query would fail, which looks like a fault. They cost money while idle. Set `demoMinReplicas = 1` to keep the demo apps warm for a test session, and put both back to 0 and redeploy when you stop. Data in Postgres and LGTM is lost on a cold start (D9). Generate load for about 10 minutes before asking the agent.

## Bicep primer

For a first read of these files.

- `param`: an input. A param with no default is required (`allowedIpRanges`). `@minLength(1)` rejects an empty list.
- `resource`: one Azure object. The string after the name is its type and API version. `existing` means "look this up, do not create it": `apps.bicep` does this for everything `foundation.bicep` made.
- `module`: another file used like a function. Its `params` go in, its `output` values come out. A module that uses another module's output waits for it, so you rarely write `dependsOn`.
- `output`: a value handed to the caller. Never output a secret.
- Loops: `[for x in list: { ... }]` makes one item per element. They are not allowed inside a ternary, so the modules put them in a `var` first.
- `@secure()`: hides a param's value from logs. These files use no secret params at all. Secrets live in Key Vault and the apps read them through the managed identity.
- `.bicepparam` files give params their values. Real ones end in `.local.bicepparam` and are git-ignored.

## The what-if rule

Run `what-if` before every `create` and read every line. `foundation.bicep` and `apps.bicep` create new resources, so the preview should show only creates. A modify or delete on anything else means stop.

## Unverified

Nothing here was deployed, so all of it is unproven. The risky parts:

- Plain http between apps (internal ingress sets `allowInsecure`), and calling an app by its name on its extra ports.
- Waking `lgtm` and `postgres` from zero replicas: Postgres has a tcp scale rule, `lgtm` has none for OTLP. `stateMinReplicas` defaults to 1 for that reason.
- `job start --yaml` for the `fault` job.
- Tracing of the copilot is not wired up: `apps.bicep` sets none of the `OTEL_EXPORTER_OTLP_TRACES_*` variables, and the Langfuse key would need its own Key Vault secret. The images have no git, so `SERVICE_VERSION` must be set too.
- OTLP through Container Apps ingress to `lgtm` with scale to zero (open since D9).
- `lgtm` as one `targetPort` plus `additionalPortMappings`, and other apps reaching `http://<fqdn>:4318`, `:9090`, `:3100` and `:3200`.
- Key Vault secret references on the first deployment, and the identity getting its roles before the apps start.
- `az acr build` with the shared `.dockerignore` (a per-Dockerfile ignore file was not relied on).
- TCP ingress for Postgres (the module sends only `external`, `targetPort` and `transport` for tcp), and whether `postgres:16` and `grafana/otel-lgtm` pull from Docker Hub without rate limits.
- The inline `fault` job command, current prices, and the CPU and memory sizes.
- One shared managed identity: a compromised app could read every vault secret. Per-app identities are the production choice.

## Stop spending

1. Set `demoMinReplicas = 0` and `stateMinReplicas = 0` and redeploy `apps.bicep`.
2. Delete the apps and jobs: `az containerapp delete` and `az containerapp job delete`, or delete the environment, which removes everything inside it.
3. The registry (Basic) and the log workspace cost a little while idle. Delete them if you are finished.
4. A budget only alerts. Check the cost view yourself.
