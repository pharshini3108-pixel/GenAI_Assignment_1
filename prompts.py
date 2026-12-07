PAPER_PAIRS = {
    "pair1": {
        "title_a": "The Case for Learned Index Structures (Kraska et al., 2018)",
        "abstract_a": (
            "Indexes are models: a B-Tree-Index can be seen as a model to map a key to the position of a record "
            "within a sorted array, a Hash-Index as a model to map a key to a position of a record within an unsorted "
            "array, and a BitMap-Index as a model to indicate if a data record exists or not. In this exploratory paper, "
            "we start from this premise and hypothesize that all existing index structures can be replaced with other "
            "types of models, including deep-learning models, which we term learned indexes. The key idea is that a "
            "model can learn the sort order or structure of lookup keys and use this signal to effectively predict the "
            "position or existence of records. We theoretically analyze under which conditions learned indexes outperform "
            "traditional index structures and describe the main challenges in designing learned index structures. Our "
            "initial results show, that by using neural nets we are able to outperform cache-optimized B-Trees by up to "
            "70% in speed while saving an order-of-magnitude in memory over several real-world data sets."
        ),
        "title_b": "SOSD: A Benchmark for Learned Indexes (Kipf et al., 2019)",
        "abstract_b": (
            "Recent work on 'learned' index structures has shown promising results, outperforming traditional index "
            "structures on several synthetic datasets. However, due to the lack of a common benchmark, an open-source "
            "implementation, and real-world datasets, it is difficult to evaluate and compare different learned index "
            "approaches. In this paper, we present SOSD, a new benchmark that allows researchers to compare their "
            "learned index structures against both traditional and other learned approaches on real-world datasets. "
            "Our preliminary results show that learned indexes can indeed outperform traditional index structures on "
            "several datasets, but also reveal that they do not yet consistently outperform well-tuned traditional "
            "baselines across all workloads and data distributions."
        ),
    },
    "pair2": {
        "title_a": "MapReduce: Simplified Data Processing on Large Clusters (Dean & Ghemawat, 2004)",
        "abstract_a": (
            "MapReduce is a programming model and an associated implementation for processing and generating large "
            "data sets. Users specify a map function that processes a key/value pair to generate a set of intermediate "
            "key/value pairs, and a reduce function that merges all intermediate values associated with the same "
            "intermediate key. Programs written in this functional style are automatically parallelized and executed "
            "on a large cluster of commodity machines. The run-time system takes care of the details of partitioning "
            "the input data, scheduling the program's execution across a set of machines, handling machine failures, "
            "and managing the required inter-machine communication. This allows programmers without any experience with "
            "parallel and distributed systems to easily utilize the resources of a large distributed system. Our "
            "implementation of MapReduce runs on a large cluster of commodity machines and is highly scalable: a "
            "typical MapReduce computation processes many terabytes of data on thousands of machines."
        ),
        "title_b": "A Comparison of Approaches to Large-Scale Data Analysis (Pavlo et al., 2009)",
        "abstract_b": (
            "There is considerable interest in the database community in the MapReduce paradigm for large-scale data "
            "analysis. Some view MapReduce as a novel way of structuring large-scale data analysis tasks that is "
            "superior to traditional parallel DBMSs, while others view it as a step backward. To help clarify the "
            "differences between these two approaches, we conducted a benchmark comparison of the open-source Hadoop "
            "implementation of MapReduce against two parallel SQL database systems on a 100-node cluster. Our results "
            "reveal that while MapReduce is easier to set up and load data into, the parallel DBMSs are strikingly "
            "faster than Hadoop across all analytical query tasks, often by an order of magnitude."
        ),
    },
    "pair3": {
        "title_a": "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (Malkov & Yashunin, 2016)",
        "abstract_a": (
            "We present a new approach for the approximate K-nearest neighbor search based on navigable small world "
            "networks with controllable hierarchy (Hierarchical NSW, HNSW). The proposed solution is fully graph-based, "
            "without any need for additional search structures, which is the main difference from previous approaches. "
            "Hierarchical NSW incrementally builds a multi-layer structure consisting from a hierarchical set of "
            "proximity graphs for nested subsets of the stored elements. Extensive performance evaluation demonstrates "
            "that the proposed general metric space search index is able to strongly outperform previous opensource "
            "state-of-the-art vector-only approaches in terms of query speed versus recall across a wide variety of "
            "datasets and dimensionalities."
        ),
        "title_b": "Faiss: A Library for Efficient Similarity Search (Douze et al., 2024)",
        "abstract_b": (
            "Vector databases typically manage large collections of embedding vectors. As AI applications grow rapidly, "
            "the number of vectors that need to be indexed and searched has reached billions. Faiss is a toolkit of "
            "indexing methods and related primitives used to search, cluster, compress and transform vectors. While "
            "graph-based indexes like HNSW achieve strong speed-recall trade-offs on medium-scale datasets, they suffer "
            "from substantial memory overhead and slow construction times when scaling to billions of vectors. We "
            "describe the design principles of Faiss and show how inverted-file partitioning combined with vector "
            "quantization and GPU acceleration overcomes memory bottlenecks to enable efficient billion-scale search."
        ),
    },
}


def build_zero_shot_prompt(pair: dict) -> str:
    return (
        "Analyze the following two scientific paper abstracts and identify the scientific conflict between them.\n\n"
        f"Paper A ({pair['title_a']}):\n{pair['abstract_a']}\n\n"
        f"Paper B ({pair['title_b']}):\n{pair['abstract_b']}\n\n"
        "Return a JSON object with:\n"
        "- conflicting_claim: the main claim on which the papers disagree\n"
        "- conflict_type: one of [contradictory_results, methodological_disagreement, replication_failure, definition_scope_mismatch, effect_size_disagreement, outdated_information]\n"
        "- explanation: two to four sentences explaining the disagreement"
    )


def build_few_shot_structured_prompt(pair: dict) -> str:
    return (
        "You are an expert scientific literature analyst. Compare Paper A and Paper B by carefully checking:\n"
        "1. What core claim Paper A makes.\n"
        "2. How Paper B's findings, baselines, or operating conditions (e.g., dataset scale, hardware, memory limits) challenge or qualify Paper A.\n"
        "3. Which conflict category fits best—distinguishing between direct contradictions, methodological/baseline differences, and scope/scale mismatches.\n\n"
        "Worked Example:\n"
        'Paper A: "Method X outperforms baseline Y by 20% on image classification."\n'
        'Paper B: "When baseline Y is properly tuned with standard data augmentation, Method X shows no statistically significant improvement."\n'
        "Output JSON:\n"
        "{\n"
        '  "conflicting_claim": "Method X outperforms baseline Y on image classification.",\n'
        '  "conflict_type": "methodological_disagreement",\n'
        '  "explanation": "Paper A reports a 20% accuracy gain for Method X over baseline Y. However, Paper B demonstrates that this advantage disappears when baseline Y is properly tuned, indicating the conflict stems from experimental setup and baseline tuning."\n'
        "}\n\n"
        "Now analyze this pair:\n\n"
        f"Paper A ({pair['title_a']}):\n{pair['abstract_a']}\n\n"
        f"Paper B ({pair['title_b']}):\n{pair['abstract_b']}\n"
    )
