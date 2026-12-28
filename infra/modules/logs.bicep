param name string
param location string
param tags object

// AWS: CloudWatch Logs (log group). Container Apps sends console logs here.
resource workspace 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: name
  location: location
  tags: tags
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    // Short retention keeps the cost of a demo near zero.
    retentionInDays: 30
  }
}

output name string = workspace.name
output id string = workspace.id
