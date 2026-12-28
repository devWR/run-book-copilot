param name string
param location string
param tags object
param logWorkspaceName string

resource workspace 'Microsoft.OperationalInsights/workspaces@2023-09-01' existing = {
  name: logWorkspaceName
}

// AWS: an ECS cluster with service discovery. Consumption profile only: you pay while replicas run.
resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: name
  location: location
  tags: tags
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: workspace.properties.customerId
        // The key is read here and never output.
        sharedKey: workspace.listKeys().primarySharedKey
      }
    }
  }
}

output name string = environment.name
output id string = environment.id
