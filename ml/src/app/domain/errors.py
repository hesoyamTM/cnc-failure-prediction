class DomainError(Exception):
    code = "domain_error"
    message = "Request failed"

    def __init__(self, message: str | None = None) -> None:
        if message is not None:
            self.message = message
        super().__init__(self.message)


class ModelFailure(DomainError):
    code = "model_failure"
    message = "Language model failed"


class LanguageModelUnavailable(DomainError):
    code = "language_model_unavailable"
    message = "Language model is not configured"


class EmbeddingsFailure(ModelFailure):
    code = "embeddings_failure"
    message = "Embeddings service unavailable"


class InvalidStepModel(DomainError):
    code = "invalid_step_model"
    message = "STEP model could not be read"


class InvalidCaseFile(DomainError):
    code = "invalid_case_file"
    message = "Input file could not be read"


class MissingCaseFile(DomainError):
    code = "missing_case_file"
    message = "Required input file is missing"


class ReferenceNotSeeded(DomainError):
    code = "reference_not_seeded"
    message = "Reference data is not loaded; run the seed command"


class ForecastNotTrained(DomainError):
    code = "forecast_not_trained"
    message = "Failure forecast model is not trained"


class RunNotFound(DomainError):
    code = "run_not_found"
    message = "Run not found"


class DocumentNotFound(DomainError):
    code = "document_not_found"
    message = "Document not found"


class DemoPartNotFound(DomainError):
    code = "demo_part_not_found"
    message = "Demo part not found"


class DecisionNotFound(DomainError):
    code = "decision_not_found"
    message = "Decision not found in this run"


class OptionNotFound(DomainError):
    code = "option_not_found"
    message = "Option not found for this decision"


class PartNotFound(DomainError):
    code = "part_not_found"
    message = "Part not found"


class TaskRequired(DomainError):
    code = "task_required"
    message = "The part has no stored task; upload an A03 task"


class TaskNotFound(DomainError):
    code = "task_not_found"
    message = "The part has no stored task"


class MachineNotFound(DomainError):
    code = "machine_not_found"
    message = "Machine not found"


class UnknownMachine(MachineNotFound):
    code = "machine_not_found"
    message = "A referenced machine is not in the catalog"


class MachineExists(DomainError):
    code = "machine_exists"
    message = "A machine with this id already exists"


class OperationNotFound(DomainError):
    code = "operation_not_found"
    message = "Operation not found"


class ResourceNotFound(DomainError):
    code = "resource_not_found"
    message = "Resource not found"


class ResourceExists(DomainError):
    code = "resource_exists"
    message = "A resource with this id already exists"


class InvalidEquipmentId(DomainError):
    code = "invalid_equipment_id"
    message = "Equipment id must be 1 to 16 letters, digits, '_' or '-'"


class InvalidVibrationFile(DomainError):
    code = "invalid_vibration_file"
    message = "Vibration telemetry file could not be read"


class RecordingNotFound(DomainError):
    code = "recording_not_found"
    message = "Vibration recording not found"
