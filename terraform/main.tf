terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 5.30.0"
    }
    random = {
      source  = "hashicorp/random"
      version = ">= 3.6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = toset([
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "sqladmin.googleapis.com",
    "cloudtrace.googleapis.com",
    "dlp.googleapis.com",
    "artifactregistry.googleapis.com",
    "aiplatform.googleapis.com",
  ])

  sa_project_roles = toset([
    "roles/secretmanager.secretAccessor",
    "roles/cloudtrace.agent",
    "roles/dlp.user",
    "roles/cloudsql.client",
    "roles/aiplatform.user",
  ])
}

resource "google_project_service" "enabled_apis" {
  for_each = local.required_apis

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "containers" {
  project       = var.project_id
  location      = var.region
  repository_id = var.service_name
  description   = "Docker images for Agentic Resume Workflow (ADK + A2A + A2UI)"
  format        = "DOCKER"

  depends_on = [google_project_service.enabled_apis]
}

resource "google_service_account" "runtime_sa" {
  project      = var.project_id
  account_id   = "${var.service_name}-sa"
  display_name = "Agentic Resume Workflow Runtime SA"
  description  = "Least-privilege runtime identity for Cloud Run A2A mesh and Flask A2UI web app."

  depends_on = [google_project_service.enabled_apis]
}

resource "google_project_iam_member" "runtime_roles" {
  for_each = local.sa_project_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.runtime_sa.email}"
}

# Secret container for GOOGLE_API_KEY (value must be provisioned out-of-band, never hardcoded).
resource "google_secret_manager_secret" "google_api_key" {
  project   = var.project_id
  secret_id = "google-api-key"

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret_iam_member" "google_api_key_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.google_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

# Ephemeral random password for Cloud SQL ADK session database user.
resource "random_password" "db_password" {
  length  = 24
  special = false
}

resource "google_secret_manager_secret" "db_password" {
  project   = var.project_id
  secret_id = "${var.service_name}-db-password"

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret_version" "db_password" {
  secret      = google_secret_manager_secret.db_password.id
  secret_data = random_password.db_password.result
}

resource "google_secret_manager_secret_iam_member" "db_password_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.db_password.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_sql_database_instance" "adk_sessions" {
  project             = var.project_id
  name                = "${var.service_name}-pg"
  database_version    = "POSTGRES_15"
  region              = var.region
  deletion_protection = false

  settings {
    tier              = var.db_tier
    availability_type = "ZONAL"

    backup_configuration {
      enabled = true
    }
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_sql_database" "adk_sessions_db" {
  project  = var.project_id
  name     = "adk_sessions"
  instance = google_sql_database_instance.adk_sessions.name
}

resource "google_sql_user" "adk_user" {
  project  = var.project_id
  name     = "adk_app"
  instance = google_sql_database_instance.adk_sessions.name
  password = random_password.db_password.result
}

resource "google_cloud_run_v2_service" "a2a_mesh" {
  project             = var.project_id
  name                = "${var.service_name}-a2a-mesh"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_INTERNAL_ONLY"
  deletion_protection = false

  template {
    service_account = google_service_account.runtime_sa.email

    scaling {
      min_instance_count = 0
      max_instance_count = 3
    }

    containers {
      image = var.image_uri

      ports {
        container_port = 8081
      }

      env {
        name  = "SERVICE_ROLE"
        value = "a2a-mesh"
      }

      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi"
        }
      }

      env {
        name = "GOOGLE_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.google_api_key.secret_id
            version = "latest"
          }
        }
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      env {
        name  = "USE_SECRET_MANAGER"
        value = "TRUE"
      }

      env {
        name  = "ENABLE_CLOUD_DLP"
        value = "TRUE"
      }

      env {
        name  = "A2A_HOST"
        value = "0.0.0.0"
      }

      env {
        name  = "A2A_PORT"
        value = "8081"
      }

      env {
        name  = "OTEL_SERVICE_NAME"
        value = "${var.service_name}-a2a-mesh"
      }
    }
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_project_iam_member.runtime_roles,
    google_secret_manager_secret_iam_member.google_api_key_accessor,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "a2a_mesh_invoker" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.a2a_mesh.name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_cloud_run_v2_service" "resume_web" {
  project             = var.project_id
  name                = "${var.service_name}-web"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account = google_service_account.runtime_sa.email

    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.adk_sessions.connection_name]
      }
    }

    containers {
      image = var.image_uri

      ports {
        container_port = 8080
      }

      env {
        name  = "SERVICE_ROLE"
        value = "web"
      }

      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi"
        }
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      env {
        name = "GOOGLE_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.google_api_key.secret_id
            version = "latest"
          }
        }
      }

      env {
        name = "PGPASSWORD"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.db_password.secret_id
            version = "latest"
          }
        }
      }

      env {
        name  = "A2A_BASE_URL"
        value = google_cloud_run_v2_service.a2a_mesh.uri
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      env {
        name  = "USE_SECRET_MANAGER"
        value = "TRUE"
      }

      env {
        name  = "ENABLE_CLOUD_DLP"
        value = "TRUE"
      }

      env {
        name  = "FLASK_HOST"
        value = "0.0.0.0"
      }

      env {
        name  = "FLASK_PORT"
        value = "8080"
      }

      env {
        name  = "DATABASE_URL"
        value = "postgresql+psycopg://${google_sql_user.adk_user.name}@/${google_sql_database.adk_sessions_db.name}?host=/cloudsql/${google_sql_database_instance.adk_sessions.connection_name}"
      }

      env {
        name  = "OTEL_SERVICE_NAME"
        value = "${var.service_name}-web"
      }
    }
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_project_iam_member.runtime_roles,
    google_secret_manager_secret_iam_member.google_api_key_accessor,
    google_secret_manager_secret_iam_member.db_password_accessor,
    google_sql_database.adk_sessions_db,
    google_sql_user.adk_user,
  ]
}
