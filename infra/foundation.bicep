// Shared base for the Container Apps. Deploy this first; apps.bicep needs its outputs and
// needs the vault secrets and images to exist before it runs.
targetScope = 'resourceGroup'

@description('Prefix for every resource name. Registry and vault names must be globally unique.')
@minLength(3)
@maxLength(12)
param namePrefix string

param location string = resourceGroup().location

param tags object = {}

module logs 'modules/logs.bicep' = {
  name: 'logs'
  params: {
    name: '${namePrefix}-logs'
    location: location
    tags: tags
  }
}

module registry 'modules/registry.bicep' = {
  name: 'registry'
  params: {
    name: '${namePrefix}acr'
    location: location
    tags: tags
  }
}

module vault 'modules/keyvault.bicep' = {
  name: 'vault'
  params: {
    name: '${namePrefix}-kv'
    location: location
    tags: tags
  }
}

module identity 'modules/identity.bicep' = {
  name: 'identity'
  params: {
    name: '${namePrefix}-id'
    location: location
    tags: tags
  }
}

module environment 'modules/environment.bicep' = {
  name: 'environment'
  params: {
    name: '${namePrefix}-env'
    location: location
    tags: tags
    logWorkspaceName: logs.outputs.name
  }
}

module roles 'modules/roles.bicep' = {
  name: 'roles'
  params: {
    principalId: identity.outputs.principalId
    registryName: registry.outputs.name
    keyVaultName: vault.outputs.name
  }
}

output registryName string = registry.outputs.name
output keyVaultName string = vault.outputs.name
output identityName string = identity.outputs.name
output environmentName string = environment.outputs.name
