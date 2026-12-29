// Every app and job. Deploy after foundation.bicep, after the vault secrets are set and after the
// images are built: an app cannot start without its image, and a secret reference fails without the value.
targetScope = 'resourceGroup'

param location string = resourceGroup().location
param tags object = {}

@description('Foundation outputs. They name the resources that foundation.bicep created.')
param registryName string
param keyVaultName string
param identityName string
param environmentName string

@description('Tag of the five images built by scripts/build_images.sh. Also reported as service.version.')
param imageTag string

@description('Only these ranges can reach /chat, which has no authentication of its own.')
@minLength(1)
param allowedIpRanges array

@description('Azure OpenAI endpoint (a URL, not a key).')
param openAiEndpoint string

@description('Azure AI Search endpoint (a URL, not a key).')
param searchEndpoint string

@description('Content Safety endpoint (a URL, not a key). Empty leaves the API without it, so the vault needs no content-safety-api-key secret yet.')
param contentSafetyEndpoint string = ''

@description('Replicas kept warm for payments, orders and frontend during a test session. Set it back to 0 afterwards.')
@minValue(0)
@maxValue(1)
param demoMinReplicas int = 0

@description('lgtm and postgres keep state in memory and take non-http traffic. At 0 they can restart empty while orders keeps running, which looks like a fault. Costs money while idle.')
@minValue(0)
@maxValue(1)
param stateMinReplicas int = 1

@allowed(['normal', 'peak'])
param loadgenProfile string = 'normal'

param lgtmImage string = 'grafana/otel-lgtm:latest'
param postgresImage string = 'postgres:16'

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' existing = {
  name: registryName
}

resource vault 'Microsoft.KeyVault/vaults@2023-07-01' existing = {
  name: keyVaultName
}

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' existing = {
  name: identityName
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' existing = {
  name: environmentName
}

var registryServer = registry.properties.loginServer
func secretRef(vaultUri string, name string) object => {
  name: name
  keyVaultUrl: '${vaultUri}secrets/${name}'
}

var openAiKey = secretRef(vault.properties.vaultUri, 'openai-api-key')
var searchKey = secretRef(vault.properties.vaultUri, 'search-api-key')
var faultToken = secretRef(vault.properties.vaultUri, 'fault-admin-token')
var postgresPassword = secretRef(vault.properties.vaultUri, 'postgres-password')
// Container Apps cannot build a value from a secret, so the author stores the whole URL, password included.
var ordersDatabaseUrl = secretRef(vault.properties.vaultUri, 'orders-database-url')

var azureSettings = [
  { name: 'AZURE_OPENAI_ENDPOINT', value: openAiEndpoint }
  { name: 'AZURE_OPENAI_API_KEY', secretRef: 'openai-api-key' }
  { name: 'AZURE_SEARCH_ENDPOINT', value: searchEndpoint }
  { name: 'AZURE_SEARCH_API_KEY', secretRef: 'search-api-key' }
]

// Only the API calls Content Safety. The secret is added only when an endpoint is set, because a
// Key Vault reference to a secret that does not exist stops the app from starting.
var contentSafetyOn = !empty(contentSafetyEndpoint)
var contentSafetySecrets = contentSafetyOn
  ? [secretRef(vault.properties.vaultUri, 'content-safety-api-key')]
  : []
var contentSafetyEnv = contentSafetyOn
  ? [
      { name: 'CONTENT_SAFETY_ENDPOINT', value: contentSafetyEndpoint }
      { name: 'CONTENT_SAFETY_API_KEY', secretRef: 'content-safety-api-key' }
    ]
  : []

var demoEnv = [
  { name: 'DEPLOYMENT_ENVIRONMENT', value: 'prod' }
  { name: 'SERVICE_VERSION', value: imageTag }
  { name: 'FAULT_ADMIN_TOKEN', secretRef: 'fault-admin-token' }
  // Unverified: OTLP through Container Apps ingress with scale to zero (D9).
  { name: 'OTEL_EXPORTER_OTLP_ENDPOINT', value: 'http://${lgtm.outputs.name}:4318' }
]

func demoCommand(service string) array => [
  'uvicorn'
  'demo_system.${service}.main:app'
  '--host'
  '0.0.0.0'
  '--port'
  '8000'
]

// Unverified: one targetPort plus additionalPortMappings on an internal app, and OTLP over it.
module lgtm 'modules/containerapp.bicep' = {
  name: 'lgtm'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'lgtm'
    image: lgtmImage
    targetPort: 3000
    additionalPorts: [4318, 9090, 3100, 3200]
    ingress: 'internal'
    cpu: '1'
    memory: '2Gi'
    minReplicas: stateMinReplicas
  }
}

module postgres 'modules/containerapp.bicep' = {
  name: 'postgres'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'postgres'
    image: postgresImage
    targetPort: 5432
    ingress: 'internal'
    transport: 'tcp'
    // The default scale rule counts http requests, which never reach a tcp-only app.
    scaleRules: [
      {
        name: 'tcp-connections'
        tcp: {
          metadata: {
            concurrentConnections: '10'
          }
        }
      }
    ]
    cpu: '0.5'
    memory: '1Gi'
    minReplicas: stateMinReplicas
    secrets: [postgresPassword]
    env: [
      { name: 'POSTGRES_DB', value: 'orders' }
      { name: 'POSTGRES_PASSWORD', secretRef: 'postgres-password' }
    ]
  }
}

module payments 'modules/containerapp.bicep' = {
  name: 'payments'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'payments'
    image: '${registryServer}/demo:${imageTag}'
    targetPort: 8000
    command: demoCommand('payments')
    minReplicas: demoMinReplicas
    secrets: [faultToken]
    env: concat(demoEnv, [
      { name: 'SERVICE_NAME', value: 'payments' }
      { name: 'PAYMENTS_FRAUD_CACHE_MAX_ENTRIES', value: '10000' }
      // Matches the container memory: the service exits itself at 90% of this (see payments.watchdog).
      { name: 'PAYMENTS_MEMORY_LIMIT', value: '512Mi' }
    ])
  }
}

module orders 'modules/containerapp.bicep' = {
  name: 'orders'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'orders'
    image: '${registryServer}/demo:${imageTag}'
    targetPort: 8000
    command: demoCommand('orders')
    minReplicas: demoMinReplicas
    secrets: [faultToken, ordersDatabaseUrl]
    env: concat(demoEnv, [
      { name: 'SERVICE_NAME', value: 'orders' }
      { name: 'ORDERS_DATABASE_URL', secretRef: 'orders-database-url' }
      { name: 'ORDERS_PAYMENTS_URL', value: 'http://${payments.outputs.name}' }
    ])
  }
}

module frontend 'modules/containerapp.bicep' = {
  name: 'frontend'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'frontend'
    image: '${registryServer}/demo:${imageTag}'
    targetPort: 8000
    command: demoCommand('frontend')
    minReplicas: demoMinReplicas
    secrets: [faultToken]
    env: concat(demoEnv, [
      { name: 'SERVICE_NAME', value: 'frontend' }
      { name: 'FRONTEND_ORDERS_URL', value: 'http://${orders.outputs.name}' }
    ])
  }
}

// The only external app. Today /chat is retrieval and answer only, so it gets no MCP URLs.
module api 'modules/containerapp.bicep' = {
  name: 'api'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'api'
    image: '${registryServer}/api:${imageTag}'
    targetPort: 8000
    ingress: 'external'
    allowedIpRanges: allowedIpRanges
    secrets: concat([openAiKey, searchKey], contentSafetySecrets)
    env: concat(azureSettings, contentSafetyEnv)
  }
}

// Deployed because D9 and D10 plan them; nothing calls them until the agent runs inside the API.
module mcpRunbookSearch 'modules/containerapp.bicep' = {
  name: 'mcp-runbook-search'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'mcp-runbook-search'
    image: '${registryServer}/mcp-runbook-search:${imageTag}'
    targetPort: 8000
    secrets: [openAiKey, searchKey]
    env: azureSettings
  }
}

// Internal only: the HTTP transport has no authentication yet (D40).
module mcpTelemetry 'modules/containerapp.bicep' = {
  name: 'mcp-telemetry'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'mcp-telemetry'
    image: '${registryServer}/mcp-telemetry:${imageTag}'
    targetPort: 8000
    env: [
      { name: 'TELEMETRY_PROMETHEUS_URL', value: 'http://${lgtm.outputs.name}:9090' }
      { name: 'TELEMETRY_LOKI_URL', value: 'http://${lgtm.outputs.name}:3100' }
      { name: 'TELEMETRY_TEMPO_URL', value: 'http://${lgtm.outputs.name}:3200' }
    ]
  }
}

module ingestionJob 'modules/containerjob.bicep' = {
  name: 'ingestion'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'ingestion'
    image: '${registryServer}/ingestion:${imageTag}'
    secrets: [openAiKey, searchKey]
    env: azureSettings
    replicaTimeout: 1800
  }
}

// Stops itself after the timeout, so a forgotten run cannot keep every app awake.
module loadgenJob 'modules/containerjob.bicep' = {
  name: 'loadgen'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'loadgen'
    image: '${registryServer}/demo:${imageTag}'
    command: ['python', '-m', 'demo_system.loadgen']
    env: [
      { name: 'LOADGEN_TARGET', value: 'http://${frontend.outputs.name}' }
      { name: 'LOADGEN_PROFILE', value: loadgenProfile }
    ]
    replicaTimeout: 900
  }
}

// Not demo_system.run_fault: it restarts the load generator through docker compose, which a job cannot do.
// The job takes the service and the switch as arguments ("none" clears), so the fault route stays
// inside the environment and the token only ever comes from the vault.
module faultJob 'modules/containerjob.bicep' = {
  name: 'fault'
  params: {
    location: location
    tags: tags
    environmentId: environment.id
    identityId: identity.id
    registryServer: registryServer
    name: 'fault'
    image: '${registryServer}/demo:${imageTag}'
    command: [
      'python'
      '-c'
      'import httpx,os,sys; r=httpx.post(os.environ["DEMO_"+sys.argv[1].upper()+"_URL"]+"/admin/fault",json={"name":None if sys.argv[2]=="none" else sys.argv[2]},headers={"Authorization":"Bearer "+os.environ["FAULT_ADMIN_TOKEN"]},timeout=15); r.raise_for_status(); print(r.status_code)'
    ]
    secrets: [faultToken]
    env: [
      { name: 'FAULT_ADMIN_TOKEN', secretRef: 'fault-admin-token' }
      { name: 'DEMO_FRONTEND_URL', value: 'http://${frontend.outputs.name}' }
      { name: 'DEMO_ORDERS_URL', value: 'http://${orders.outputs.name}' }
      { name: 'DEMO_PAYMENTS_URL', value: 'http://${payments.outputs.name}' }
    ]
    replicaTimeout: 120
  }
}

output apiFqdn string = api.outputs.fqdn
