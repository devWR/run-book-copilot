param name string
param location string
param tags object

// AWS: Secrets Manager. Secret values are set by hand with `az keyvault secret set`, never in Bicep.
resource vault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: name
  location: location
  tags: tags
  properties: {
    tenantId: tenant().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    // Access comes from role assignments, so one model (RBAC) decides who reads secrets.
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
  }
}

output name string = vault.name
output id string = vault.id
output uri string = vault.properties.vaultUri
