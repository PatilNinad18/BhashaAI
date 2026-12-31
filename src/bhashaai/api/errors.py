"""Stable public error codes. Exception details never cross the API or worker boundary."""

MESSAGES = {
    "invalid_request": "Invalid request. Provide nonempty English text and supported language codes.",
    "input_limit": "Input exceeds the frozen token or character limit. Shorten the source and try again.",
    "experimental_disabled": "Experimental transformations are disabled. Enable them on the local server and explicitly opt in.",
    "queue_full": "The local inference queue is full. Try again later.",
    "job_not_found": "The job does not exist or its retention period has expired.",
    "unavailable": "The local inference service is shutting down.",
    "timeout": "The inference job timed out.",
    "cancelled": "The inference job was cancelled.",
    "gpu_busy": "Another managed BhashaAI session holds the GPU. Close it and retry.",
    "configuration_invalid": "The local model configuration or runtime could not be verified.",
    "worker_failure": "The local inference worker failed. Check the model environment and GPU availability.",
    "invalid_output": "The inference worker returned an invalid or empty response.",
    "translation_incomplete": "The intermediate translation was incomplete. The experimental transformation was skipped.",
    "transformation_incomplete": "The experimental response did not finish normally. Its partial output is available for research inspection.",
    "forbidden_origin": "This origin is not permitted by the local API.",
    "internal_error": "An internal service error occurred.",
    "not_found": "The requested API resource does not exist.",
    "method_not_allowed": "The HTTP method is not supported for this resource.",
}


class ApiProblem(Exception):
    def __init__(self, code, status=500):
        self.code = code if code in MESSAGES else "internal_error"
        self.status = status
        super().__init__(MESSAGES[self.code])
