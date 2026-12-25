[![Signal Atlas · Semantic map of machine learning papers](overview.svg)](https://hellfire3675.github.io/signal-atlas/)

# Signal Atlas

**[Explore the map](https://hellfire3675.github.io/signal-atlas/) · [Paper list](papers.tsv) · [Benchmark questions](queries.tsv) · [Ranking code](search.mjs)**

Search 36 machine learning papers by meaning or by keyword. Compare the results, open the original papers on arXiv and follow their nearest neighbors. The collection spans language models, retrieval, efficiency, vision, image generation and alignment.

## Try it

- Select **Fine-tuning**. Inspect the LoRA result, then compare it with QLoRA.
- Try **Grounded answers** and switch between Hybrid and Keyword. The question mentions a chatbot. The hybrid method puts a paper about chatbot judges above the target RAG paper. Keyword search finds the target first.
- Click the **Vision** legend entry to filter by topic. Select a node to see its semantic neighbors. Swipe horizontally across the graph on a narrow screen.
- Open **Benchmark** to inspect every target and rank. Select a question to run it in the current search mode.

## What powers the search

| Component | Approach |
| --- | --- |
| Corpus | arXiv paper titles, identifiers, short editorial summaries and hand-assigned topics |
| Encoder | Pretrained quantized MiniLM, mean pooling over non-padded token outputs, L2 normalization |
| Vector search | Exact cosine ranking over 384-dimensional embeddings |
| Keyword search | BM25 with k1 = 1.2 and b = 0.75 over aliases, titles and summaries |
| Hybrid search | Reciprocal rank fusion with offset 10 and one-based ranks. Documents without a lexical hit receive no lexical vote |
| Map | Union of each paper’s three nearest neighbors, projected to two dimensions by a seeded force layout |

The graph has 36 nodes and 75 undirected edges. Links represent similarity, not citations. Topics determine colors only. Two-dimensional distances distort the original geometry. Search always uses the full vectors.

## Retrieval evaluation

Each question has one intended paper. The table reports how often that target appeared first or in the first three results. Mean reciprocal rank (MRR) averages 1 divided by the target rank across all questions. A missing result contributes zero.

| Method | First | Top three | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 10/12 | 12/12 | 0.903 |
| MiniLM cosine | 9/12 | 12/12 | 0.861 |
| Hybrid | 10/12 | 12/12 | 0.917 |

These are 12 hand-written questions for a small curated collection. Several papers can be relevant even when only one is labeled. The results describe this demo and do not establish that any method is generally superior.

## Run and test

```sh
git clone https://github.com/Hellfire3675/signal-atlas.git
cd signal-atlas
python -m http.server 8000 --bind 127.0.0.1
```

Open [localhost:8000](http://127.0.0.1:8000/). Use a second terminal with Node.js 22 or newer to verify the graph and reproduce the benchmark from the committed index.

```sh
node --test search.test.mjs
node evaluate.mjs
```

## Rebuild the embeddings

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python build.py
node evaluate.mjs
```

[build.py](build.py) encodes the title and summary of each paper, creates the neighbor graph, embeds the questions and writes [index.json](index.json). To adapt the collection, edit the TSV files, keep the same columns, update corpus-specific labels and test expectations, then rebuild. The scripts use a pinned revision of the [Xenova ONNX conversion](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9) of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Weights are downloaded separately and verified with SHA-256.

## Browser behavior

The graph, example queries and evaluation use precomputed embeddings. Custom vector and hybrid searches load about 36 MB of model and runtime files from Hugging Face and jsDelivr. The [worker](embed.mjs) runs inference locally with [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html) and [Tokenizers.js](https://github.com/huggingface/tokenizers.js). Query text stays in the browser. A visible message reports any fallback to keyword search.

Only titles and summaries are indexed. A paper’s linked arXiv entry is the primary source for its claims and publication history.
