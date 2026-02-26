from transformers import BartForConditionalGeneration, BartTokenizer, pipeline
import torch
import os

def start_interactive_cli():
    model_path = "./final_sdg_model"

    if not os.path.exists(model_path):
        print(f"[ERROR] The directory {model_path} does not exist.")
        return

    print("Loading model and tokenizer explicitly...")

    try:
        model = BartForConditionalGeneration.from_pretrained(model_path)
        tokenizer = BartTokenizer.from_pretrained(model_path)
        
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device_index = 0 if torch.cuda.is_available() else -1
        
        model.to(device_name)
        
    except Exception as e:
        print(f"\n[ERROR] Failed to load model/tokenizer. Details: {e}")
        return

    print("\n" + "="*50)
    print("SDG SUMMARIZER: HEALTH & CLIMATE ACTION")
    print("Type your text below to summarize it.")
    print("Type 'quit' or 'exit' to stop the program.")
    print("="*50 + "\n")

    while True:
        user_input = input("\nEnter text to summarize: \n> ")

        if user_input.lower() in ['quit', 'exit']:
            break

        if not user_input.strip():
            continue

        print("\nSummarizing...")
        try:
            inputs = tokenizer(user_input, return_tensors="pt", max_length=1024, truncation=True).to(device_index)

            summary_ids = model.generate(
                inputs["input_ids"],
                num_beams=10,              # Search for the best #num# sequences
                max_length=150,            # Max of length
                min_length=85,             # Min of length
                length_penalty=0.5,        # Making sure that the summarizes are short, higher penalty === shorter summary
                no_repeat_ngram_size=4,    # Prevent repeating phrases
                repetition_penalty=3.5,    # Prevent to copy the same text from the original text
                encoder_no_repeat_ngram_size=4,
                early_stopping=True
            )

            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
            if "Source:" in summary:
                summary = summary.split("Source:")[0].strip()

            # def check_copy_rate(source, summary):
            #     source_words = set(source.lower().split())
            #     summary_words = set(summary.lower().split())
            #     overlap = len(source_words.intersection(summary_words)) / len(summary_words)
            #     return overlap

            stop_phrases = [
                "Source:", "[Source]", "Sources:", "If you have any questions", 
                "I'm sorry", "Feel free to ask", "Edit:", "I don't know how to sum it up"
            ]

            for phrase in stop_phrases:
                if phrase in summary:
                    summary = summary.split(phrase)[0].strip()

            summary = summary.rstrip(" ([")

            # overlap_score = check_copy_rate(user_input, summary)
            # print(f"Originality Score: {100 - (overlap_score * 100):.1f}%")

            print("\n" + "-"*30)
            print("SUMMARY:")
            print(summary)
            print("-"*30)
            
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    start_interactive_cli()