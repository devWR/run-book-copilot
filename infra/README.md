# Infrastructure

`main.bicep` describes the Azure resources Runbook Copilot already uses. They were first created by hand.
The template adopts them: deploying it with the same names changes nothing unless a value differs.

## What it covers

- Azure OpenAI account with three deployments: `gpt-4.1-mini` (answers), `gpt-4o` (judge), `text-embedding-ada-002` (embeddings).
- Azure AI Search, Free tier.
- The monthly budget of 50 with alerts at 50%, 80% and 100% of actual cost. A budget only alerts; it never stops spending.

Not covered:
- The resource group. Its tags hold organisation metadata that must not be in a public repository.
- Resources the app does not use.
- Container Apps, Key Vault and managed identity. They come in milestone 5.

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
