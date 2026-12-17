variable "project_id" {
  description = "Google Cloud project ID where resources will be deployed."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run, Cloud SQL, and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Base resource name prefix for the Agentic Resume Workflow services."
  type        = string
  default     = "agentic-resume-workflow"
}

variable "image_uri" {
  description = "Container image URI stored in Artifact Registry for Cloud Run services."
  type        = string
}

variable "db_tier" {
  description = "Cloud SQL PostgreSQL machine tier for persistent ADK session state."
  type        = string
  default     = "db-f1-micro"
}
