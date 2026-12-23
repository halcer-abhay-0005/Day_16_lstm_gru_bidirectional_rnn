# Sequence labelling: forward vs bidirectional

| model | params | offline acc | offline recall | streaming acc | streaming recall |
|---|---|---|---|---|---|
| forward | 11042 | 0.798 | 0.578 | 0.798 | 0.578 |
| bidirectional-matched | 11834 | 0.956 | 0.891 | 0.682 | 0.378 |
| bidirectional-wide | 22082 | 1.000 | 0.999 | 0.656 | 0.354 |
