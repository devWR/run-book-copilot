param name string
param location string
param tags object = {}
param environmentId string
param identityId string
param registryServer string
param image string

@description('Port the container listens on. Other ports go in additionalPorts.')
param targetPort int
param additionalPorts array = []

@allowed(['external', 'internal', 'none'])
param ingress string = 'internal'

@allowed(['auto', 'http', 'http2', 'tcp'])
param transport string = 'auto'

@description('CIDR ranges allowed to reach an external app. Ignored for internal ingress.')
param allowedIpRanges array = []

@description('Items are { name, value } or { name, secretRef }.')
param env array = []

@description('Items are { name, keyVaultUrl }. The identity reads them, so it needs vault access first.')
param secrets array = []

param command array = []
param args array = []
param cpu string = '0.25'
param memory string = '0.5Gi'
param minReplicas int = 0
param maxReplicas int = 1

@description('Extra scale rules, for example a tcp rule: the default rule only counts http requests.')
param scaleRules array = []

var portMappings = [
  for p in additionalPorts: {
    external: false
    targetPort: p
  }
]

// Only external ingress is filtered; internal traffic is already limited to the environment.
var allowRules = [
  for (range, i) in allowedIpRanges: {
    name: 'allow-${i}'
    ipAddressRange: range
    action: 'Allow'
  }
]

// No rules means every address is allowed, so an empty list on an external app must close it instead.
var denyAll = [
  {
    name: 'deny-all'
    ipAddressRange: '0.0.0.0/0'
    action: 'Deny'
  }
]
var ipRestrictions = ingress != 'external' ? [] : (empty(allowedIpRanges) ? denyAll : allowRules)

// http-only settings (redirect, IP rules, extra ports) are not valid on tcp ingress.
var tcpIngress = {
  external: ingress == 'external'
  targetPort: targetPort
  transport: 'tcp'
}

var httpIngress = {
  external: ingress == 'external'
  targetPort: targetPort
  transport: transport
  // Internal apps call each other over plain http, and an http redirect would break clients that do not follow it.
  allowInsecure: ingress == 'internal'
  additionalPortMappings: portMappings
  ipSecurityRestrictions: ipRestrictions
}

var ingressConfig = ingress == 'none' ? null : (transport == 'tcp' ? tcpIngress : httpIngress)

// AWS: an ECS Fargate service or App Runner, with the task role replaced by a managed identity.
resource app 'Microsoft.App/containerApps@2024-03-01' = {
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
      activeRevisionsMode: 'Single'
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
      ingress: ingressConfig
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
      scale: {
        minReplicas: minReplicas
        maxReplicas: maxReplicas
        rules: empty(scaleRules) ? null : scaleRules
      }
    }
  }
}

output name string = app.name
@description('Internal DNS name; callers inside the environment use the app name instead.')
output fqdn string = ingress == 'none' ? '' : app.properties.configuration.ingress.fqdn
