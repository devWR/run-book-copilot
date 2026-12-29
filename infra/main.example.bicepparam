// Copy to main.local.bicepparam (git-ignored) and fill in real values.
using './main.bicep'

param openAiName = 'oai-example'
param openAiLocation = 'swedencentral'
param deployments = [
  {
    name: 'gpt-4.1-mini'
    model: 'gpt-4.1-mini'
    version: '2025-04-14'
    skuName: 'GlobalStandard'
    capacity: 100
    versionUpgradeOption: 'OnceNewDefaultVersionAvailable'
  }
  {
    name: 'gpt-4o'
    model: 'gpt-4o'
    version: '2024-11-20'
    skuName: 'Standard'
    capacity: 50
    versionUpgradeOption: 'OnceNewDefaultVersionAvailable'
  }
  {
    name: 'text-embedding-ada-002'
    model: 'text-embedding-ada-002'
    version: '2'
    skuName: 'Standard'
    capacity: 120
    versionUpgradeOption: 'NoAutoUpgrade'
  }
]
param searchName = 'srch-example'
param searchLocation = 'westeurope'
param contentSafetyName = 'cs-example'
param contentSafetyLocation = 'swedencentral'
param budgetStartDate = '2026-12-01T00:00:00Z'
param budgetEndDate = '2036-12-01T00:00:00Z'
param budgetContactEmails = [
  'alerts@example.com'
]
