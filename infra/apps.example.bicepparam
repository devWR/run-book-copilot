// Copy to apps.local.bicepparam (git-ignored) and fill in real values.
using './apps.bicep'

param registryName = 'rbcopilotacr'
param keyVaultName = 'rbcopilot-kv'
param identityName = 'rbcopilot-id'
param environmentName = 'rbcopilot-env'
param imageTag = 'v1'
// Documentation range; use your own public address.
param allowedIpRanges = ['203.0.113.0/24']
param openAiEndpoint = 'https://oai-example.openai.azure.com'
param searchEndpoint = 'https://search-example.search.windows.net'
param demoMinReplicas = 0
param stateMinReplicas = 1
param loadgenProfile = 'normal'
