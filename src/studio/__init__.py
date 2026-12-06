"""SmartRetrain Studio: a self-service MLOps platform layer.

The original SmartRetrain API (``/api/...``) runs a fixed, guided experiment on the
FreshRetail sample. Studio (``/api/v2/...``) generalises the same engines so any
team can bring its own tabular CSV:

* Datasets      - upload any CSV, infer a schema, choose target / timestamp / features
* Training jobs - asynchronous jobs with live logs, metrics, runtime and proxy cost
* Model registry- versioned model packages with approval status and lineage
* Endpoints     - deploy an approved package, invoke it with JSON or CSV
* Monitoring    - upload production batches; PSI/KS drift, F1 decay, the cost-aware
                  policy gate, automatic retraining, quality gate, promote or rollback
"""
