param name string
param location string
param tags object

// AWS: ECR. Basic is the cheapest tier and is enough for five small images.
resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: name
  location: location
  tags: tags
  sku: {
    name: 'Basic'
  }
  properties: {
    // Images are pulled with the managed identity; the shared admin password is never created.
    adminUserEnabled: false
  }
}

output name string = registry.name
output id string = registry.id
output loginServer string = registry.properties.loginServer
