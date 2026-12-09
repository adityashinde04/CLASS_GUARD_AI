
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from threading import RLock
from typing import Optional
from uuid import uuid4


@dataclass
class Job:
    id: str
    name: str
    status: str = "queued"
    created_at: str = field(
        default_factory=lambda: datetime.now().isoformat()
    )
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    result: object = None
    error: Optional[str] = None
    future: object = None


class JobManager:

    def __init__(self, max_workers=2):

        self.executor = ThreadPoolExecutor(
            max_workers=max_workers
        )

        self.jobs = {}
        # Reentrant so helpers can be called while the lock is held.
        self.lock = RLock()

    def submit(self, function, *args, name="Background Job", **kwargs):

        job_id = uuid4().hex[:12]

        job = Job(
            id=job_id,
            name=name
        )

        with self.lock:
            self.jobs[job_id] = job

        def run_job():

            with self.lock:
                job.status = "running"
                job.started_at = datetime.now().isoformat()

            try:

                result = function(*args, **kwargs)

                with self.lock:
                    job.result = result
                    job.status = "completed"

            except Exception as error:

                with self.lock:
                    job.error = str(error)
                    job.status = "failed"

                raise

            finally:

                with self.lock:
                    job.completed_at = datetime.now().isoformat()

            return result

        future = self.executor.submit(run_job)

        with self.lock:
            job.future = future

        return job_id

    def get_job(self, job_id):

        with self.lock:
            return self.jobs.get(job_id)

    def get_status(self, job_id):

        job = self.get_job(job_id)

        if job is None:
            return None

        return {
            "id": job.id,
            "name": job.name,
            "status": job.status,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
            "error": job.error
        }

    def get_result(self, job_id):

        job = self.get_job(job_id)

        if job is None:
            raise KeyError("Job not found.")

        if job.status == "failed":
            raise RuntimeError(job.error)

        if job.status != "completed":
            return None

        return job.result

    def list_jobs(self):

        with self.lock:
            jobs = list(self.jobs.values())

            return [
                {
                    "id": job.id,
                    "name": job.name,
                    "status": job.status,
                    "created_at": job.created_at,
                    "started_at": job.started_at,
                    "completed_at": job.completed_at,
                    "error": job.error,
                }
                for job in jobs
            ]

    def shutdown(self, wait=True):
        self.executor.shutdown(wait=wait)


# Shared job manager
job_manager = JobManager(max_workers=2)
