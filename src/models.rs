//! Curated catalog of lightweight multimodal (vision) models that can be run
//! locally through an OpenAI-compatible endpoint (Ollama, llama.cpp, LM Studio,
//! MLX). This is documentation-as-data: `--models` prints it.

pub struct ModelEntry {
    pub name: &'static str,
    pub family: &'static str,
    pub size: &'static str,
    pub notes: &'static str,
    pub ollama: &'static str,
    pub llama_cpp: &'static str,
    pub lm_studio: &'static str,
    pub mlx: &'static str,
}

pub fn catalog() -> Vec<ModelEntry> {
    vec![
        ModelEntry {
            name: "Gemma 3n E2B",
            family: "Gemma 3n (Google)",
            size: "~2B effective params, ~2-3 GB (Q4)",
            notes: "Best small-footprint default. Strong on-screen text reading and layout \
                    description, fast on CPU/low-end GPUs. Great fit for this app's default `gemma-3n`.",
            ollama: "ollama run gemma3n:e2b",
            llama_cpp: "llama-server -m gemma-3n-E2B-it-Q4_K_M.gguf --mmproj mmproj-gemma-3n-E2B-it-Q8_0.gguf --port 8080",
            lm_studio: "LM Studio → search \"gemma-3n-e2b\" → download → start server on 127.0.0.1:1234",
            mlx: "mlx-vlm --model mlx-community/gemma-3n-E2B-it-4bit --port 8080",
        },
        ModelEntry {
            name: "Gemma 3n E4B",
            family: "Gemma 3n (Google)",
            size: "~4B effective params, ~3-5 GB (Q4)",
            notes: "Higher quality than E2B with a modest memory increase. Good mid-tier choice \
                    when the screen has dense text or complex UI.",
            ollama: "ollama run gemma3n:e4b",
            llama_cpp: "llama-server -m gemma-3n-E4B-it-Q4_K_M.gguf --mmproj mmproj-gemma-3n-E4B-it-Q8_0.gguf --port 8080",
            lm_studio: "LM Studio → search \"gemma-3n-e4b\" → download → start server",
            mlx: "mlx-vlm --model mlx-community/gemma-3n-E4B-it-4bit --port 8080",
        },
        ModelEntry {
            name: "Gemma 4 (small vision)",
            family: "Gemma 4 (Google)",
            size: "~4B-9B, ~3-6 GB (Q4)",
            notes: "Newer generation; improved instruction following and text recognition. \
                    Pick the smallest vision-capable variant your RAM allows (4B class preferred \
                    for low-end hardware).",
            ollama: "ollama run gemma4:4b  # or the smallest vision variant listed",
            llama_cpp: "llama-server -m gemma-4-*-Q4_K_M.gguf --mmproj mmproj-gemma-4-*.gguf --port 8080",
            lm_studio: "LM Studio → search \"gemma-4\" → download smallest vision variant → start server",
            mlx: "mlx-vlm --model mlx-community/gemma-4-4b-4bit --port 8080",
        },
        ModelEntry {
            name: "Qwen2.5-VL 3B",
            family: "Qwen-VL (Alibaba)",
            size: "3B, ~2-3 GB (Q4)",
            notes: "Excellent OCR and document/screen understanding at small size. Good for \
                    dense text and tables. Strong runner-up to Gemma 3n.",
            ollama: "ollama run qwen2.5vl:3b",
            llama_cpp: "llama-server -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen2.5-VL-3B-Q8_0.gguf --port 8080",
            lm_studio: "LM Studio → search \"qwen2.5-vl-3b\" → download → start server",
            mlx: "mlx-vlm --model mlx-community/Qwen2.5-VL-3B-Instruct-4bit --port 8080",
        },
        ModelEntry {
            name: "Qwen3-VL 2B/4B",
            family: "Qwen3-VL (Alibaba)",
            size: "2B ~1.5-2 GB (Q4), 4B ~3-4 GB (Q4)",
            notes: "Newest small Qwen vision line. Very good at reading UI text and describing \
                    layout; the 2B is the smallest usable option here.",
            ollama: "ollama run qwen3-vl:2b   # or qwen3-vl:4b",
            llama_cpp: "llama-server -m Qwen3-VL-2B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen3-VL-2B-Q8_0.gguf --port 8080",
            lm_studio: "LM Studio → search \"qwen3-vl\" → download 2B or 4B → start server",
            mlx: "mlx-vlm --model mlx-community/Qwen3-VL-2B-Instruct-4bit --port 8080",
        },
        ModelEntry {
            name: "LFM3-Omni-2B",
            family: "LFM3 (Liquid AI)",
            size: "2B, ~1.5 GB (Q4_0) + ~0.4 GB mmproj",
            notes: "Ultra-lightweight omni model with vision input. Fastest option for very \
                    low-end hardware; fewer params means less fine detail on dense screens. \
                    Used in this repo's headless smoke test.",
            ollama: "ollama run lfm3-omni:2b",
            llama_cpp: "llama-server -m LFM3-Omni-2B-Q4_0.gguf --mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf --port 8095",
            lm_studio: "LM Studio → search \"LFM3-Omni\" → download 2B → start server",
            mlx: "mlx-vlm --model mlx-community/LFM3-Omni-2B-4bit --port 8080",
        },
    ]
}

pub fn print_catalog() {
    let entries = catalog();
    println!("local-screen-reader — curated BYO-model catalog");
    println!("All models run locally. Point base_url at any OpenAI-compatible endpoint.\n");

    for (i, m) in entries.iter().enumerate() {
        println!("{:>2}. {}  [{}]", i + 1, m.name, m.family);
        println!("      approx size : {}", m.size);
        println!("      notes       : {}", m.notes);
        println!("      Ollama      : {}", m.ollama);
        println!("      llama.cpp   : {}", m.llama_cpp);
        println!("      LM Studio   : {}", m.lm_studio);
        println!("      MLX         : {}", m.mlx);
        println!();
    }

    println!("── Runtime setup ────────────────────────────────────────────────────");
    println!();
    println!("Ollama (easiest)");
    println!("  1. Install from https://ollama.com/download or `curl -fsSL https://ollama.com/install.sh | sh`");
    println!("  2. Pull a model:            ollama pull gemma3n:e2b");
    println!("  3. Ollama listens on        http://127.0.0.1:11434/v1  (OpenAI-compatible)");
    println!("  4. Set base_url in ~/.config/local-screen-reader/config.toml:");
    println!("       base_url = \"http://127.0.0.1:11434/v1\"");
    println!("       model    = \"gemma3n:e2b\"");
    println!();
    println!("llama.cpp / llama-server (lowest overhead, best for low-end hardware)");
    println!("  1. Build or download llama-server (https://github.com/ggml-org/llama.cpp)");
    println!("  2. Download a GGUF model + its `mmproj` vision projector");
    println!("  3. Run:  llama-server -m MODEL.gguf --mmproj MMPROJ.gguf --port 8080");
    println!("  4. Endpoint: http://127.0.0.1:8080/v1  (set model to the GGUF path or model id)");
    println!();
    println!("LM Studio (GUI, no CLI required)");
    println!("  1. Install LM Studio and download a vision model from the Discover tab");
    println!("  2. Start the local server (Developer tab) on 127.0.0.1:1234");
    println!("  3. base_url = \"http://127.0.0.1:1234/v1\"");
    println!();
    println!("MLX (Apple Silicon)");
    println!("  1. pip install mlx-vlm;  mlx_vlm.server --model <model> --port 8080");
    println!("  2. base_url = \"http://127.0.0.1:8080/v1\"");
    println!();
    println!("Tip: verify with `curl -s $base_url/models`. Set LSR_BASE_URL/LSR_MODEL to override config.");
}
