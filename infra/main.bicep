// Describes the Azure resources Runbook Copilot already uses. Deploy only after a reviewed what-if:
// these resources were created by hand, and a property mismatch can change a live resource.
targetScope = 'resourceGroup'

@description('Azure OpenAI account that holds the model deployments.')
param openAiName string

@description('Region of the Azure OpenAI account. Model availability decided this (Sweden Central).')
param openAiLocation string

@description('Model deployments. Names are what the app config refers to.')
param deployments array

@description('Azure AI Search service (Free tier: one per subscription, 50 MB).')
param searchName string

param searchLocation string

@description('Content Safety account for Prompt Shields. Empty: no account. Its name becomes the endpoint host, so it must be unique across Azure.')
param contentSafetyName string = ''

@description('Region of the Content Safety account.')
param contentSafetyLocation string = 'swedencentral'

@description('Monthly budget in the subscription currency. A budget only alerts; it never stops spending.')
param budgetAmount int = 50

@description('Budget start, first day of a month. Azure does not allow changing it later.')
param budgetStartDate string

param budgetEndDate string

@description('Who receives budget alerts. Real values live in the git-ignored local parameter file.')
param budgetContactEmails array

// AWS: Amazon Bedrock (model access is enabled per account; no deployments)
resource openAi 'Microsoft.CognitiveServices/accounts@2025-06-01' = {
  name: openAiName
  location: openAiLocation
  kind: 'OpenAI'
  sku: {
    name: 'S0'
  }
  properties: {
    customSubDomainName: openAiName
    publicNetworkAccess: 'Enabled'
    networkAcls: {
      defaultAction: 'Allow'
    }
    allowProjectManagement: false
    // Reported by the live account; not yet in the Bicep type definition.
    #disable-next-line BCP037
    storedCompletionsDisabled: false
  }
}

// One at a time: parallel deployment updates on the same account fail.
@batchSize(1)
resource modelDeployments 'Microsoft.CognitiveServices/accounts/deployments@2025-06-01' = [
  for d in deployments: {
    parent: openAi
    name: d.name
    sku: {
      name: d.skuName
      capacity: d.capacity
    }
    properties: {
      model: {
        format: 'OpenAI'
        name: d.model
        version: d.version
      }
      raiPolicyName: 'Microsoft.DefaultV2'
      versionUpgradeOption: d.versionUpgradeOption
    }
  }
]

// AWS: Amazon OpenSearch Service
resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: searchName
  location: searchLocation
  sku: {
    name: 'free'
  }
  properties: {
    replicaCount: 1
    partitionCount: 1
    hostingMode: 'default'
    publicNetworkAccess: 'enabled'
    semanticSearch: 'free'
    disableLocalAuth: false
    encryptionWithCmk: {
      enforcement: 'Unspecified'
    }
    networkRuleSet: {
      // The live service reports this value; the type definition lags behind the API.
      #disable-next-line BCP037
      bypass: 'None'
    }
    authOptions: {
      apiKeyOnly: {}
    }
  }
}

// AWS: Amazon Bedrock Guardrails
resource contentSafety 'Microsoft.CognitiveServices/accounts@2025-06-01' = if (!empty(contentSafetyName)) {
  name: contentSafetyName
  location: contentSafetyLocation
  kind: 'ContentSafety'
  sku: {
    name: 'F0'
  }
  properties: {
    customSubDomainName: contentSafetyName
    publicNetworkAccess: 'Enabled'
    networkAcls: {
      defaultAction: 'Allow'
    }
  }
}

// AWS: AWS Budgets
resource budget 'Microsoft.Consumption/budgets@2023-05-01' = {
  name: 'budget-runbook-copilot'
  properties: {
    category: 'Cost'
    amount: budgetAmount
    timeGrain: 'Monthly'
    timePeriod: {
      startDate: budgetStartDate
      endDate: budgetEndDate
    }
    notifications: {
      actual50: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 50
        thresholdType: 'Actual'
        contactEmails: budgetContactEmails
      }
      actual80: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 80
        thresholdType: 'Actual'
        contactEmails: budgetContactEmails
      }
      actual100: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100
        thresholdType: 'Actual'
        contactEmails: budgetContactEmails
      }
    }
  }
}

output searchEndpoint string = 'https://${search.name}.search.windows.net'
output openAiEndpoint string = openAi.properties.endpoint
output contentSafetyEndpoint string = contentSafety.?properties.endpoint ?? ''
