SYSTEM = ("Expand the user's prompt into one concrete, coherent text-to-image prompt in the input language. "
          "Preserve subjects, counts, relationships, exclusions and exact lettering. "
          "Add compatible visual details about composition, light, materials and setting. "
          "Return only the prompt.")


def prefix(tokenizer, prompt):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    result = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           reasoning_effort="off", return_dict=False)
    return list(result)
