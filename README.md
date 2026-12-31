# SoftMV

> **Archived Code / Known Issues:** This repository is archived as originally released for Findings of ACL 2023 and is not actively maintained. Known issues found in code review:
> - **`save()` crashes (`prompt/modules/wrapper.py:172`):** Calls `model_to_save.save_pretrained(path)`, but `ContinuousPrompt` inherits from `nn.Module` rather than `PreTrainedModel` (`AttributeError`).
> - **`from_pretrained()` bugs (`prompt/modules/wrapper.py:159,161-163`):** The `mlp` branch loads weights into `mlp_head` instead of `mlp`, and `pattern_id` is passed positionally into `pattern_lang`.
> - **Shape bug in prompt encoder (`prompt/modules/wrapper.py:259,263,269`):** Missing `.squeeze()` in the `mlp` branch (and `lstm` with `prompt_length == 1`), causing `IndexError` when `prompt_length > 1` or shape mismatch when `prompt_length == 1`.
> - **Greek verbalizer homoglyph (`prompt/pvps/xnli_pvp.py:22`):** `"entailment": ["Nαί"]` starts with Latin capital `N` (`U+004E`) instead of Greek capital `Ν` (`U+039D`). Also note Vietnamese NFD `"dạ"` / neutral `"lẽ"`, Turkish contradiction `"hiçbir"`, infinitive verb forms in `QAMAPPING` for `de`/`fr`/`ru` (`xnli_pvp.py:28,30,36-37,43`), and `prompt/utils.py:217-222` silently selecting `ids[-1]` on multi-subword verbalizers even when `force_single_token=True`.
> - **Other reproducibility gaps:** Running `--do_eval` without `--do_train` hits `UnboundLocalError` on `best_model` (`prompt/trainers/singleton_trainer.py:262-265`); `parameters.py:85` hardcodes `/data2/lsa/.cache`; `full.sh` hardcodes `CUDA_VISIBLE_DEVICES=1,2,3,4,5`; `cs_patternization.py:39` omits `sw` and `ur`; paper text writes `yes/no/maybe` while `xnli_pvp.py:12` uses `right/wrong/maybe`; `requirements.txt` and dataset/`MUSE_dict` setup docs are missing.

The source code of paper ["Enhancing Cross-lingual Natural Language Inference by Soft Prompting with Multilingual Verbalizer"](https://aclanthology.org/2023.findings-acl.88/) at Findings of ACL 2023.

## Citation

```bibtex
@inproceedings{li-etal-2023-enhancing-cross,
    title = "Enhancing Cross-lingual Natural Language Inference by Soft Prompting with Multilingual Verbalizer",
    author = "Li, Shuang  and
      Hu, Xuming  and
      Liu, Aiwei  and
      Yang, Yawen  and
      Ma, Fukun  and
      Yu, Philip S.  and
      Wen, Lijie",
    editor = "Rogers, Anna  and
      Boyd-Graber, Jordan  and
      Okazaki, Naoaki",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2023",
    month = jul,
    year = "2023",
    address = "Toronto, Canada",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.findings-acl.88",
    doi = "10.18653/v1/2023.findings-acl.88",
    pages = "1361--1374"
}
```
