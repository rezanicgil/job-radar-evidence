# Job Radar

A job asks for 36 months of C++. Your CV shows 30. Job Radar finds that line in your CV and puts it next to the requirement, in Turkish or English. You decide whether it is enough.

[Try it with a sample CV](https://huggingface.co/spaces/rezanicgil/job-radar-evidence) · [How I built it](https://www.rezan.dev/project/job-radar-evidence)

![An English requirement for 36 months of C++, with the Turkish CV line that shows 30 months marked as partial evidence](research/review.png)

- **Your CV stays in your browser.** The search and the models run on your device.
- **You see the source.** Each result is a passage from the CV with its page number.
- **There is no match score from a model.** The percentage counts the requirements you marked as fully supported.

## What the fine-tuning experiments established

I trained small models to help with the search and tested them on held-out data. Most of them were not good enough to decide for the reader, so the reader decides.

| Experiment | Result |
| --- | --- |
| Find the Turkish translation of an English passage. The last layer of MiniLM, trained on 1,027 pairs from the Python documentation | First place in 674 of 721 new pairs, up from 669. On ten job requirements the right CV passage did not move up |
| Label a passage as full, partial or no evidence. Trained on 69 synthetic pairs | 14 of 30 correct. It missed all ten partial cases |
| Pick the sentences that contain a requirement, in English postings | 75.5% F1 on the SkillSpan test sentences |
| Mark the exact words that name a skill | 22.9% F1. The published reference reaches 62.5% |

You can use the first model in the demo under **Search settings**, or search by shared words without downloading anything.

[Every experiment, with its data and limits](research/details.md) · [Recorded predictions](https://rezanicgil-job-radar-evidence.static.hf.space/model.html)

## Run it

With Python 3.13, in a virtual environment:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
python -m pip install -r releases/evidence-space/requirements.txt
python scripts/demo.py
```

Then open http://127.0.0.1:7860. This version sends the CV to the server on your own computer, which deletes it after reading.

## Where things are

| Folder | Contents |
| --- | --- |
| [releases/static-space](releases/static-space) | The browser app |
| [releases/evidence-space](releases/evidence-space) | The Flask version |
| [scripts](scripts) | Training, evaluation and data collection |
| [reports](reports) | Results as JSON and dated job market counts |
| [research](research) | Method, details and a [walkthrough with a real requirement](research/portfolio.md) |

A [browser test](.github/workflows/static-review.yml) reviews a fictional CV in two languages on every push.

## AI tools

I built this with AI coding assistants. The commits by Codex are marked as such.

## License

[Apache 2.0](LICENSE)
