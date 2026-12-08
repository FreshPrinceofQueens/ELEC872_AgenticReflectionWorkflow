# Prompt experiments for the original Gemini reflection lab.
# Keep this file alongside the working utils.py and coffee_sales.csv.
import re
import json
from pathlib import Path
from datetime import datetime
import utils

def generate_chart_code(instruction: str, model: str, out_path_v1: str, generation_guidance: str = "") -> str:
    """Generate Python code to make a plot with matplotlib using tag-based wrapping."""

    prompt = f"""
    You are a data visualization expert.
    {generation_guidance}

    Return your answer *strictly* in this format:

    <execute_python>
    # valid python code here
    </execute_python>

    Do not add explanations, only the tags and the code.

    The code should create a visualization from a DataFrame 'df' with these columns:
    - date   (datetime64 — already parsed; use df['date'].dt.year, df['date'].dt.month, etc.)
    - time   (string, HH:MM — do NOT concatenate or combine with the date column)
    - cash_type (string: 'card' or 'cash')
    - card (string)
    - price (number)
    - coffee_name (string)
    - quarter (int, 1–4 — already computed, use directly)
    - month  (int, 1–12 — already computed, use directly)
    - year   (int, e.g. 2024 — already computed, use directly)

    User instruction: {instruction}

    Requirements for the code:
    1. Assume the DataFrame is already loaded as 'df'.
    2. Use matplotlib for plotting.
    3. Add clear title, axis labels, and legend if needed.
    4. Save the figure as '{out_path_v1}' with dpi=300.
    5. Do not call plt.show().
    6. Close all plots with plt.close().
    7. Add all necessary import python statements
    8. CRITICAL: 'date' is datetime64 — never use string concatenation on it.
       Filter by year/quarter using the 'year' and 'quarter' integer columns.
    9. Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    10. Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    11. Stick to basic, widely supported matplotlib functions (bar, plot, legend, title, xlabel, ylabel, tight_layout, savefig).
    
    Return ONLY the code wrapped in <execute_python> tags.
    """

    response = utils.get_response(model, prompt)
    return response


def reflect_on_image_and_regenerate(
    chart_path: str,
    instruction: str,
    model_name: str,
    out_path_v2: str,
    code_v1: str,
    reflection_guidance: str = "",
) -> tuple[str, str]:
    """
    Critique the chart IMAGE and the original code against the instruction, 
    then return refined matplotlib code.
    Returns (feedback, refined_code_with_tags).
    Supports Google Gemini.
    """
    media_type, b64 = utils.encode_image_b64(chart_path)
    

    prompt = f"""
    You are a data visualization expert.
    Your task: critique the attached chart and the original code against the given instruction,
    then return improved matplotlib code.
    {reflection_guidance}

    Original code (for context):
    {code_v1}

    OUTPUT FORMAT (STRICT):
    1) First line: a valid JSON object with ONLY the "feedback" field.
    Example: {{"feedback": "The legend is unclear and the axis labels overlap."}}

    2) After a newline, output ONLY the refined Python code wrapped in:
    <execute_python>
    ...
    </execute_python>

    3) Import all necessary libraries in the code. Don't assume any imports from the original code.

    HARD CONSTRAINTS:
    - Do NOT include Markdown, backticks, or any extra prose outside the two parts above.
    - Use pandas/matplotlib only (no seaborn).
    - Assume df already exists; do not read from files.
    - Save to '{out_path_v2}' with dpi=300.
    - Always call plt.close() at the end (no plt.show()).
    - Include all necessary import statements.
    - Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    - Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    - Stick to basic, widely supported matplotlib functions.
    
    IMPORTANT: The 'date' column is already a pandas datetime64 type.
    - Do NOT concatenate 'date' with 'time' using string operations.
    - To filter by year/quarter, use: df[df['year'] == 2024] or df['date'].dt.year == 2024
    - The 'quarter' and 'year' columns already exist as integers; use them directly.

    Schema (columns available in df):
    - date   (datetime64 — already parsed; use df['date'].dt.year, etc.)
    - time   (string, HH:MM — do NOT concatenate with date)
    - cash_type (string: 'card' or 'cash')
    - card   (string)
    - price  (float)
    - coffee_name (string)
    - quarter (int, 1–4)
    - month  (int, 1–12)
    - year   (int)
    
    CRITICAL TYPE RULE: 'date' is already datetime64.
    - NEVER do: df['date'] + ' ' + df['time']  ← this will crash
    - ALWAYS filter by year/quarter using the integer columns: df[df['year'] == 2024]

    Instruction:
    {instruction}
    """


    # Use Google Gemini for text and image input
    content = utils.image_gemini_call(model_name, prompt, media_type, b64)

    # --- Parse ONLY the first JSON line (feedback) ---
    lines = content.strip().splitlines()
    json_line = lines[0].strip() if lines else ""

    try:
        obj = json.loads(json_line)
    except Exception as e:
        # Fallback: try to capture the first {...} in all the content
        m_json = re.search(r"\{.*?\}", content, flags=re.DOTALL)
        if m_json:
            try:
                obj = json.loads(m_json.group(0))
            except Exception as e2:
                obj = {"feedback": f"Failed to parse JSON: {e2}", "refined_code": ""}
        else:
            obj = {"feedback": f"Failed to find JSON: {e}", "refined_code": ""}

    # --- Extract refined code from <execute_python>...</execute_python> ---
    m_code = re.search(r"<execute_python>([\s\S]*?)</execute_python>", content)
    refined_code_body = m_code.group(1).strip() if m_code else ""
    refined_code = utils.ensure_execute_python_tags(refined_code_body)

    feedback = str(obj.get("feedback", "")).strip()
    return feedback, refined_code


def run_workflow(
    dataset_path: str,
    user_instructions: str,
    generation_model: str,
    reflection_model: str,   
    image_basename: str = "chart",
    generation_guidance: str = "",
    reflection_guidance: str = "",
):
    """
    End-to-end pipeline:
      1) load dataset
      2) generate V1 code
      3) execute V1 → produce chart_v1.png
      4) reflect on V1 (image + original code) → feedback + refined code
      5) execute V2 → produce chart_v2.png

    Returns a dict with all artifacts (codes, feedback, image paths).
    """
    # 0) Load dataset; utils handles parsing and feature derivations (e.g., year/quarter)
    df = utils.load_and_prepare_data(dataset_path)
    utils.print_html(df.sample(n=5), title="Random Sample of Dataset")

    # Paths to store charts
    out_v1 = f"{image_basename}_v1.png"
    out_v2 = f"{image_basename}_v2.png"

    # 1) Generate code (V1)
    utils.print_html("Step 1: Generating chart code (V1)… 📈")
    code_v1 = generate_chart_code(
        instruction=user_instructions,
        model=generation_model,
        out_path_v1=out_v1,
        generation_guidance=generation_guidance,
    )
    utils.print_html(code_v1, title="LLM output with first draft code (V1)")

    # 2) Execute V1 (hard-coded: extract <execute_python> block and run immediately)
    utils.print_html("Step 2: Executing chart code (V1)… 💻")
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code_v1)
    if match:
        initial_code = match.group(1).strip()
        utils.run_generated_code(initial_code, df, model=generation_model)
    utils.print_html(out_v1, is_image=True, title="Generated Chart (V1)")

    # 3) Reflect on V1 (image + original code) to get feedback and refined code (V2)
    utils.print_html("Step 3: Reflecting on V1 (image + code) and generating improvements… 🔁")
    feedback, code_v2 = reflect_on_image_and_regenerate(
        chart_path=out_v1,
        instruction=user_instructions,
        model_name=reflection_model,
        out_path_v2=out_v2,
        code_v1=code_v1,  # pass original code for context
        reflection_guidance=reflection_guidance,
    )
    utils.print_html(feedback, title="Reflection feedback on V1")
    utils.print_html(code_v2, title="LLM output with revised code (V2)")

    # 4) Execute V2 (hard-coded: extract <execute_python> block and run immediately)
    utils.print_html("Step 4: Executing refined chart code (V2)… 🖼️")
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code_v2)
    if match:
        reflected_code = match.group(1).strip()
        utils.run_generated_code(reflected_code, df, model=reflection_model)
    utils.print_html(out_v2, is_image=True, title="Regenerated Chart (V2)")

    return {
        "code_v1": code_v1,
        "chart_v1": out_v1,
        "feedback": feedback,
        "code_v2": code_v2,
        "chart_v2": out_v2,
    }


# === Prompt variations ===
BASELINE = (
    "Create a plot comparing Q1 coffee sales in 2024 and 2025 "
    "using the data in coffee_sales.csv."
)

ANALYTICAL = """Create a grouped bar chart comparing monthly coffee sales
revenue in Q1 of 2024 and 2025. Calculate revenue by summing the price column.
Include January, February and March, distinct colors for each year,
revenue values above each bar, a descriptive title and a legend.
Identify missing or incomplete periods. Do not treat missing data as zero sales."""

GOAL_ORIENTED = """You are creating a visualization for a coffee shop manager.
Help the manager understand how sales performance changed between Q1 2024
and Q1 2025. Select the most appropriate visualization to communicate the
comparison accurately. Prioritize business insights, readability, accurate
comparisons, minimal visual clutter and clear communication of data limitations.
Do not make claims unsupported by the data."""

GENERATION_GUIDANCE = """Before generating the visualization, consider:
1. What analytical question is the user asking?
2. What aggregation is appropriate?
3. Which chart type best communicates the information?
4. Are there missing values or incomplete time periods?
5. Could the visualization lead to misleading conclusions?
Perform these considerations internally before generating the final code."""

REFLECTION_GUIDANCE = """Evaluate the chart and code using these criteria:
1. Analytical correctness: calculations, aggregations and data limitations.
2. Instruction adherence: answer the question and include requested elements.
3. Visual clarity: chart type, axis labels, title, legend and readability.
4. Accessibility: distinguishable colors, legible text and minimal clutter.
5. Code quality: correctness, readability and potential runtime errors.
Identify the most significant weaknesses and address them in the revised code.
Preserve the original chart's strengths and avoid unnecessary changes."""

# Change only this value if your working Gemini model has a different ID.
MODEL = "gemini-3.8-flash"

EXPERIMENTS = [
    ("P0_baseline", BASELINE, "", ""),
    ("P1_analytical", ANALYTICAL, "", ""),
    ("P2_goal_oriented", GOAL_ORIENTED, "", ""),
    ("P3_generation_prompt", BASELINE, GENERATION_GUIDANCE, ""),
    ("P4_reflection_prompt", BASELINE, "", REFLECTION_GUIDANCE),
]

if __name__ == "__main__":
    output_dir = Path("prompt_results") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for name, instruction, gen_guidance, ref_guidance in EXPERIMENTS:
        print(f"\nRunning {name}")
        record = {
            "generation_model": MODEL,
            "reflection_model": MODEL,
            "instruction": instruction,
            "generation_guidance": gen_guidance,
            "reflection_guidance": ref_guidance,
        }
        try:
            record.update(run_workflow(
                dataset_path="coffee_sales.csv",
                user_instructions=instruction,
                generation_model=MODEL,
                reflection_model=MODEL,
                image_basename=str(output_dir / name),
                generation_guidance=gen_guidance,
                reflection_guidance=ref_guidance,
            ))
            record["status"] = "completed" if all(
                Path(record[k]).is_file() for k in ("chart_v1", "chart_v2")
            ) else "missing_chart"
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            print(f"{name} failed: {exc}")
        results[name] = record
        # Save after every experiment, including failures.
        (output_dir / "results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"\nResults saved in {output_dir}")
