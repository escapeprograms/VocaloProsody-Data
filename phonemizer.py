import json
from Tools.STARS.scripts.mixedtext2phoneme import get_phone, process_mixed

def phonemize(text):
    zh_args = {
        'use_tone': False,
        'with_phsep': False,
        'add_eos_bos': False
    }
    latin_args = {
        'latin_lang': "english",
        'with_phsep': False,
        'add_eos_bos': False
    }

    struct, raw = process_mixed(text, zh_args, latin_args)
    words, phs, ph2word, ph_gb_word_nosil = get_phone(struct)
    return words, phs, ph2word, ph_gb_word_nosil


def phonemize_batch(metadata_file_path):
    items_processed = 0
    items_skipped = 0
    try:
        with open(metadata_file_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    except FileNotFoundError:
        print(f"Error: Metadata file not found at {metadata_file_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {metadata_file_path}")
        return
    except Exception as e:
        print(f"Error reading {metadata_file_path}: {e}")
        return
    

    for item in metadata:
        item_name = item.get("item_name", "Unknown Item")

        #make defaults
        item["ph"] = []
        item["ph2words"] = []
        
        if not item.get("word"):
            print(f"Skipping '{item_name}': no 'word' field")
            items_skipped += 1
            continue

        if item.get("ph") and item.get("ph2words"):
            print(f"Skipping '{item_name}': already done")
            items_skipped += 1
            continue
        
        text = " ".join(item.get("word"))
        words, phs, ph2word, ph_gb_word_nosil = phonemize(text)

        item["ph"] = phs
        item["ph2words"] = ph2word
        items_processed += 1

    try:
        with open(metadata_file_path, 'w', encoding='utf-8') as f:
            # Use indent=2 for a nicely formatted JSON file
            json.dump(metadata, f, indent=2)
        
        print(f"\nSuccessfully updated {metadata_file_path} with transcriptions.")
    
    except Exception as e:
        print(f"Error writing updates to {metadata_file_path}: {e}")

    
    print(f"Phonemizer complete. Processed: {items_processed}, Skipped: {items_skipped}")