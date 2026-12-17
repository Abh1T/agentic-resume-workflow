output "web_app_url" {
  description = "Public Cloud Run URL for the Flask A2UI web application."
  value       = google_cloud_run_v2_service.resume_web.uri
}

output "a2a_mesh_url" {
  description = "Cloud Run URL for the A2A multi-agent mesh service."
  value       = google_cloud_run_v2_service.a2a_mesh.uri
}

output "service_account_email" {
  description = "Least-privilege service account email used by Cloud Run services."
  value       = google_service_account.runtime_sa.email
}

output "artifact_registry_repo" {
  description = "Artifact Registry Docker repository path for container images."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}"
}
