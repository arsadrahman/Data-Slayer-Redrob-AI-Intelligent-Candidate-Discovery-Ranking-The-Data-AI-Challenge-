"""Structured representation of the released Job Description.

The JD ("Senior AI Engineer — Founding Team", Redrob AI) is unusually explicit:
it lists the ideal profile, the must-have skills, the nice-to-haves, the hard
disqualifiers, and — in the closing note to hackathon participants — the exact
traps planted in the dataset. We parse it ONCE (here, by hand, offline) into a
typed rubric. No LLM is called at ranking time; this is a static, auditable
config that any reviewer can read against the JD line by line.

Every entry below cites the JD clause it comes from so the design is defensible
in the Stage-5 "defend your work" interview.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Free-text JD used for the semantic (TF-IDF / embedding) similarity channel.
# This is a faithful condensation of the released JD focused on the SIGNAL
# (what the role needs), with title noise removed.
# ---------------------------------------------------------------------------
JD_SEMANTIC_TEXT = """
Senior AI Engineer for the founding team of an AI-native talent intelligence
platform. Own the intelligence layer: the ranking, retrieval and matching
systems that decide what recruiters see when they search for candidates.
Production experience with embeddings-based retrieval systems such as
sentence-transformers, BGE, E5 or OpenAI embeddings deployed to real users,
including handling embedding drift, index refresh and retrieval-quality
regression. Production experience with vector databases or hybrid search
infrastructure: Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch
or FAISS. Strong Python and code quality. Hands-on experience designing
evaluation frameworks for ranking systems: NDCG, MRR, MAP, offline-to-online
correlation and A/B test interpretation. Has shipped at least one end-to-end
ranking, search, recommendation or matching system to real users at meaningful
scale at a product company. Strong opinions about retrieval (hybrid vs dense),
evaluation (offline vs online) and LLM integration (when to fine-tune vs
prompt). Scrappy product-engineering attitude; ships working systems fast.
Nice to have: LLM fine-tuning with LoRA, QLoRA or PEFT; learning-to-rank models
such as XGBoost or neural rankers; HR-tech or recruiting or marketplace
products; distributed systems and large-scale inference optimization;
open-source contributions in AI and ML. NLP and information retrieval depth.
""".strip()

# ---------------------------------------------------------------------------
# Ideal profile ("How to read between the lines" section of the JD).
# ---------------------------------------------------------------------------
IDEAL_YOE_MIN = 5.0          # "5-9 years" band
IDEAL_YOE_MAX = 9.0
IDEAL_YOE_SWEET_MIN = 6.0    # "6-8 years total experience" — the imagined ideal
IDEAL_YOE_SWEET_MAX = 8.0
# "we'll seriously consider candidates outside the band if other signals are strong"
YOE_SOFT_FLOOR = 3.0
YOE_SOFT_CEIL = 12.0

# "of which 4-5 are in applied ML/AI roles at product companies (not pure services)"
IDEAL_AI_YEARS = 4.0

# ---------------------------------------------------------------------------
# Role / title interpretation.
# The decisive signal against keyword-stuffer traps: a "Marketing Manager" with
# every AI buzzword listed is NOT a fit; an engineer whose career shows they
# built search/ranking/recsys IS, even without the buzzwords. We grade the
# candidate's actual functional role from title + career history.
# ---------------------------------------------------------------------------

# Tier A — core fit: applied ML / AI / IR / search / ranking roles.
ROLE_CORE_AI = [
    "machine learning engineer", "ml engineer", "applied ml", "applied scientist",
    "ai engineer", "ai research engineer", "nlp engineer", "search engineer",
    "data scientist", "research engineer", "deep learning", "recommendation",
    "relevance engineer", "ranking engineer",
]
# Tier B — strong adjacent: software/data/backend engineering (can grow into role;
# JD's current stack is "BM25 + rule-based", built by generalist engineers).
ROLE_ENGINEERING = [
    "software engineer", "backend engineer", "data engineer", "analytics engineer",
    "full stack", "fullstack", "platform engineer", "cloud engineer", "devops",
    "data analyst", "frontend engineer", "mobile developer", "java developer",
    ".net developer", "qa engineer", "sre", "site reliability",
]
# Tier Z — non-engineering functions. Listing AI skills here is the classic trap.
ROLE_NON_TECH = [
    "marketing manager", "hr manager", "human resources", "accountant",
    "sales executive", "business analyst", "operations manager", "project manager",
    "content writer", "graphic designer", "customer support", "mechanical engineer",
    "civil engineer", "recruiter", "account manager",
]

# ---------------------------------------------------------------------------
# Must-have capability evidence (JD "Things you absolutely need").
# Matched against skills + all career/summary text (so plain-language
# Tier-5 candidates who describe the work without buzzwords still score).
# ---------------------------------------------------------------------------
MUST_HAVE = {
    "embedding_retrieval": [
        "embedding", "embeddings", "sentence-transformer", "sentence transformers",
        "bge", "e5", "semantic search", "dense retrieval", "vector search",
        "nearest neighbor", "ann ", "text embedding",
    ],
    "vector_db_hybrid_search": [
        "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch",
        "elastic search", "faiss", "vector database", "vector db", "hybrid search",
        "bm25", "lucene", "solr", "annoy", "hnsw",
    ],
    "ranking_recsys_search": [
        "ranking", "rank ", "learning to rank", "ltr", "recommendation", "recommender",
        "recsys", "search relevance", "relevance", "retrieval", "matching system",
        "personalization", "candidate generation",
    ],
    "python": ["python", "pytorch", "numpy", "pandas", "scikit-learn", "sklearn"],
    "eval_frameworks": [
        "ndcg", "mrr", "map@", "mean average precision", "a/b test", "ab test",
        "offline evaluation", "online evaluation", "evaluation framework",
        "precision@", "recall@", "experimentation",
    ],
}

# ---------------------------------------------------------------------------
# Nice-to-have ("Things we'd like you to have but won't reject you for").
# ---------------------------------------------------------------------------
NICE_TO_HAVE = {
    "llm_finetune": ["lora", "qlora", "peft", "fine-tune", "fine tuning", "finetuning",
                     "instruction tuning", "rlhf", "sft"],
    "ltr_models": ["xgboost", "lightgbm", "learning to rank", "lambdamart", "neural rank"],
    "hrtech_marketplace": ["hr-tech", "hrtech", "recruiting", "recruitment", "ats",
                           "marketplace", "talent", "hiring", "two-sided"],
    "distributed_systems": ["distributed", "kafka", "spark", "ray", "kubernetes",
                            "inference optimization", "low latency", "throughput",
                            "triton", "onnx", "quantization"],
    "open_source": ["open-source", "open source", "github", "maintainer", "contributor",
                    "pypi", "oss"],
    "nlp_ir": ["nlp", "natural language", "information retrieval", "ir ", "transformer",
               "bert", "llm", "rag", "question answering"],
}

# ---------------------------------------------------------------------------
# Hard disqualifiers ("Things we explicitly do NOT want" + "disqualifiers we
# actually apply"). Each applies a penalty, not always an outright zero, because
# the JD itself hedges ("we will probably not move forward").
# ---------------------------------------------------------------------------

# "People who have only worked at consulting/services firms ... in their entire
# career." -> heavy penalty only if the WHOLE career is services.
SERVICES_FIRMS = [
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "ltimindtree", "mphasis",
    "deloitte", "pwc", "ey", "kpmg", "dxc", "igate", "syntel", "hexaware",
]
SERVICES_INDUSTRIES = ["it services", "consulting"]

# "primary expertise is computer vision, speech, or robotics without significant
# NLP/IR exposure" -> penalty when CV/speech dominates and NLP/IR absent.
CV_SPEECH_ROBOTICS = [
    "computer vision", "image classification", "object detection", "segmentation",
    "speech recognition", "tts", "text-to-speech", "asr", "robotics", "slam",
    "point cloud", "lidar", "ocr", "gans", "image generation", "pose estimation",
]
NLP_IR_TERMS = ["nlp", "natural language", "information retrieval", "retrieval",
                "search", "ranking", "embedding", "transformer", "bert", "llm", "rag"]

# Location: "Pune/Noida preferred ... Hyderabad, Pune, Mumbai, Delhi NCR welcome.
# Outside India: case-by-case, no visa sponsorship."
PREFERRED_CITIES = ["pune", "noida"]
ACCEPTABLE_INDIA_CITIES = ["hyderabad", "mumbai", "delhi", "ncr", "gurgaon",
                           "gurugram", "bengaluru", "bangalore", "indore", "chennai"]

# ---------------------------------------------------------------------------
# Scoring weights. These define the FIT score (capability/role/JD match) before
# the behavioral availability multiplier is applied. They are intentionally
# explicit and sum-documented so the model is auditable and defensible.
# Tuned to reflect JD emphasis: role authenticity and core-ML capability matter
# most; the JD repeatedly says title/function is the decisive anti-trap signal.
# ---------------------------------------------------------------------------
WEIGHTS = {
    "role_fit": 0.25,        # functional role authenticity (anti keyword-stuffer)
    "must_have": 0.20,       # coverage of absolutely-needed capabilities
    "semantic": 0.15,        # TF-IDF / embedding similarity to JD intent
    "experience": 0.11,      # YOE band + applied-AI years
    "engagement": 0.07,      # continuous recruiter-demand / activity (tie-breaker)
    "nice_to_have": 0.07,    # bonus capabilities
    "product_company": 0.07, # product vs pure-services career
    "location": 0.04,        # geography preference (soft)
    "education": 0.04,       # institution tier (minor; JD: "skills are teachable")
}

# Behavioral availability multiplier bounds (JD: "a perfect-on-paper candidate
# who hasn't logged in for 6 months ... is, for hiring purposes, not actually
# available. Down-weight them appropriately.")
BEHAVIORAL_MULT_MIN = 0.55
BEHAVIORAL_MULT_MAX = 1.0   # availability can only DOWN-weight (JD: "down-weight" the unavailable), never inflate above capability fit

# Disqualifier penalty multipliers (applied to the FIT score).
PENALTY_SERVICES_ONLY = 0.45
PENALTY_CV_SPEECH_NO_NLP = 0.60
PENALTY_NON_TECH_ROLE = 0.30      # strong: the headline keyword-stuffer trap
PENALTY_JOB_HOPPER = 0.85         # "switching companies every 1.5 years"
PENALTY_RECENT_LANGCHAIN_ONLY = 0.80

# Honeypots are forced to relevance tier 0 in ground truth and >10% in top-100
# is an instant disqualification. We zero them out entirely.
HONEYPOT_SCORE = 0.0

# Reference "today" for recency math (dataset is anchored to mid-2026).
DATASET_TODAY = "2026-06-01"
