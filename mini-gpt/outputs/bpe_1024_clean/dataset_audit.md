# WikiText-2 dataset audit and cleanup report

The project contains the WikiText-2 training file, which is deterministically split 90/10 before cleaning. The tokenizer is trained only on the cleaned training split.

| metric | original source | cleaned combined text |
| --- | ---: | ---: |
| characters | 10,780,437 | 10,034,133 |
| UTF-8 bytes | 10,797,148 | 10,050,844 |
| total lines | 36,718 | 1 |
| empty lines | 0 | 0 |
| whitespace-only lines | 12,951 | 0 |
| non-empty lines | 23,767 | 1 |
| whitespace percentage | 19.715% | 17.155% |
| literal `<unk>` markers | 54,625 | 0 |
| average non-empty line length | 451.50 | 10034133.00 |
| repeated blank-line runs | 1,190 | 0 |

## WikiText structural markers

Original counts: `@-@` = 16,906, `@,@` = 2,699, `@.@` = 3,194. All are converted to normal punctuation in the cleaned dataset.

## Applied changes

- `normalized_@,@`: 2,699
- `normalized_@-@`: 16,906
- `normalized_@.@`: 3,194
- `normalized_heading_lines`: 6,211
- `removed_blank_or_whitespace_lines`: 12,951
- `removed_literal_unk_markers`: 54,625

The cleanup removes only whitespace/structural source artifacts and literal unknown placeholders. Heading words, ordinary words, punctuation, and sentence-ending punctuation are preserved. Cleaned train and validation files are written independently after splitting the original source, preventing validation text from reaching BPE training.
