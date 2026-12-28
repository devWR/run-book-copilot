param name string
param location string
param tags object

// AWS: an IAM role shared by every task. One identity is simpler, but a compromised app can then
// read every vault secret; per-app identities are the production choice.
resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: name
  location: location
  tags: tags
}

output name string = identity.name
output id string = identity.id
output principalId string = identity.properties.principalId
