# LLM Security, Role-Based Access Control, and Citation Attribution

## Access-Controlled Indexing and Data Isolation
In multi-domain enterprise RAG architectures, documents from clinical, legal, and finance repositories must carry immutable metadata tags (`domain`, `classification`, `jurisdiction`, `source_file`, `chunk_id`). Retrieval filters enforce role-based access control (RBAC) prior to context assembly so unauthorized passages never enter the LLM prompt window, mitigating indirect prompt injection and cross-tenant data leakage.

## Attribution Scoring and Claim-Level Provenance
To support regulatory audits under GDPR Article 22 and clinical decision support standards, modern explainable QA pipelines compute explicit attribution scores for every generated sentence against retrieved chunks. Combining normalized token overlap, n-gram containment, TF-IDF cosine similarity, and numeric/entity exactness allows downstream verifiers to highlight exact supporting spans and detect unsupported numeric claims before presenting an answer to the end user.
