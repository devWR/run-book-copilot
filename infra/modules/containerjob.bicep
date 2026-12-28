param name string
param location string
param tags object = {}
param environmentId string
param identityId string
param registryServer string
param image string

@description('Items are { name, value } or { name, secretRef }.')
param env array = []

@description('Items are { name, keyVaultUrl }.')
param secrets array = []

param command array = []
param args array = []
param cpu string = '0.25'
param memory string = '0.5Gi'

@description('Seconds a run may take before Container Apps stops it.')
param replicaTimeout int = 900

// AWS: an ECS RunTask started by hand (a one-off task, no schedule).
resource job 'Microsoft.App/jobs@2024-03-01' = {
  name: name
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${identityId}': {}
    }
  }
  properties: {
    environmentId: environmentId
    configuration: {
      triggerType: 'Manual'
      replicaTimeout: replicaTimeout
      replicaRetryLimit: 0
      manualTriggerConfig: {
        parallelism: 1
        replicaCompletionCount: 1
      }
      registries: [
        {
          server: registryServer
          identity: identityId
        }
      ]
      secrets: [
        for s in secrets: {
          name: s.name
          keyVaultUrl: s.keyVaultUrl
          identity: identityId
        }
      ]
    }
    template: {
      containers: [
        {
          name: name
          image: image
          command: empty(command) ? null : command
          args: empty(args) ? null : args
          env: env
          resources: {
            cpu: json(cpu)
            memory: memory
          }
        }
      ]
    }
  }
}

output name string = job.name
