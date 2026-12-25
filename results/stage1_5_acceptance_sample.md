# Stage 1.5 Symbolic Reasoning v0.1 — 50-Fact Acceptance Sample

- **Database copy used**: `data/corpus_stage1_reasoning.db` (copied from `data/corpus_stage1_copy.db`; `data/corpus.db` and `data/corpus_stage1_copy.db` untouched)
- **Schema version**: `3`
- **Total derived facts (initial run)**: `91`
- **Counts by rule**: {'is_a_transitivity': 45, 'part_of_transitivity': 2, 'has_property_inheritance': 21, 'symmetric': 23}
- **Depth breakdown**: {'1': 87, '2': 4}
- **Overrides blocked**: `0` | **Conflicts**: `0`
- **Reasoning runtime**: `0.0110s` (0 LLM calls)
- **Sample composition (`n=50`, `seed=42`)**: {'has_property_inheritance': 21, 'part_of_transitivity': 2, 'is_a_transitivity': 19, 'symmetric': 8} — includes ALL `2` `PART_OF` facts and ALL `21` inherited `HAS_PROPERTY` facts.

## Recorded Acceptance Verdicts

- **Review provenance**: Reviewed assisted by AI, not completely hand-checked
- **Overall sample accuracy**: **43 / 50** (`86.0%`), `FALSE = [3, 4, 5, 8, 16, 36, 50]`

| Rule | True | False | Total | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| `has_property_inheritance` | 16 | 5 | 21 | `76.2%` |
| `part_of_transitivity` | 2 | 0 | 2 | `100.0%` |
| `is_a_transitivity` | 18 | 1 | 19 | `94.7%` |
| `symmetric` | 7 | 1 | 8 | `87.5%` |

## Post-Premise Removal Recompute (Reasoning Copy Only)

- **Removed edge on `data/corpus_stage1_reasoning.db`**: `(non-volatile memory, is_a, semiconductor memory)` (`source_db_unchanged=True`)
- **Invalidated immediately before recompute**: `8`
- **New derived facts total**: **`83`** (down from `91`, runtime `0.0107s`)
- **New counts by rule**: {'is_a_transitivity': 37, 'part_of_transitivity': 2, 'has_property_inheritance': 21, 'symmetric': 23}
- **Removed derived facts**: [['eeprom', 'is_a', 'semiconductor memory'], ['eprom', 'is_a', 'semiconductor memory'], ['flash memory', 'is_a', 'semiconductor memory'], ['magnetic-core memory', 'is_a', 'semiconductor memory'], ['optical disc', 'is_a', 'semiconductor memory'], ['prom', 'is_a', 'semiconductor memory'], ['read-only memory', 'is_a', 'semiconductor memory'], ['rom', 'is_a', 'semiconductor memory']]

### 1. `battery-backed RAM --[has]--> limited non-volatile duration` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.850] (battery-backed RAM, has, limited non-volatile duration)
  [stored] (battery-backed RAM, is_a, semi-volatile memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_2 | A typical goal when using a semi-volatile memory is to provide the high performance and durability associated with volatile memories while providing some benefits of non-volatile memory.'
  [stored] (semi-volatile memory, has, limited non-volatile duration) [conf=1.000] | src: 'Computer_memory.txt::chunk_2 | The term is used to describe a memory that has some limited non-volatile duration after power is removed, but then data is ultimately lost.'
```

### 2. `h --[has_property]--> pairwise linearly independent column` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.850] (h, has_property, pairwise linearly independent column)
  [stored] (h, is_a, parity-check matrix) [conf=1.000] | src: 'Hamming_code.txt::chunk_5 | and 𝐇:=(AIn−k) is called a parity-check matrix.'
  [stored] (parity-check matrix, has_property, pairwise linearly independent column) [conf=1.000] | src: 'Hamming_code.txt::chunk_0 | For each integer r ≥ 2 there is a code-word with block length n = 2r − 1 and message length k = 2r − r − 1. Hence the rate of Hamming codes is R = k / n = 1 − r / (2r − 1), which is the highest possible for codes with minimum distance of three (i.e., the minimal number of bit changes needed to go from any code word to any other code word is three) and block length 2r − 1. The parity-check matrix of a Hamming code is constructed by listing all columns of length r that are non-zero, which means that the dual code of the Hamming code is the shortened Hadamard code, also known as a Simplex code.'
```

### 3. `nvSRAM --[has]--> limited non-volatile duration` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.850` | Verdict: `[FALSE]`
```text
[derived: has_property_inheritance, d=1, conf=0.850] (nvSRAM, has, limited non-volatile duration)
  [stored] (nvSRAM, is_a, semi-volatile memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_2 | A typical goal when using a semi-volatile memory is to provide the high performance and durability associated with volatile memories while providing some benefits of non-volatile memory.'
  [stored] (semi-volatile memory, has, limited non-volatile duration) [conf=1.000] | src: 'Computer_memory.txt::chunk_2 | The term is used to describe a memory that has some limited non-volatile duration after power is removed, but then data is ultimately lost.'
```

### 4. `triple repetition code --[has_block_length]--> 2r - 1` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.850` | Verdict: `[FALSE]`
```text
[derived: has_property_inheritance, d=1, conf=0.850] (triple repetition code, has_block_length, 2r - 1)
  [stored] (triple repetition code, is_a, Hamming code) [conf=1.000] | src: 'Hamming_code.txt::chunk_1 | This triple repetition code is a Hamming code with m = 2, since there are two parity bits, and 22 − 2 − 1 = 1 data bit.'
  [stored] (Hamming code, has_block_length, 2r - 1) [conf=1.000] | src: 'Hamming_code.txt::chunk_0 | In computer science and telecommunications, Hamming codes are a family of linear error-correcting codes.Hamming codes can detect one-and two-bit errors, or correct one-bit errors without detection of uncorrected errors.'
```

### 5. `triple repetition code --[has_message_length]--> 2r - r - 1` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.850` | Verdict: `[FALSE]`
```text
[derived: has_property_inheritance, d=1, conf=0.850] (triple repetition code, has_message_length, 2r - r - 1)
  [stored] (triple repetition code, is_a, Hamming code) [conf=1.000] | src: 'Hamming_code.txt::chunk_1 | This triple repetition code is a Hamming code with m = 2, since there are two parity bits, and 22 − 2 − 1 = 1 data bit.'
  [stored] (Hamming code, has_message_length, 2r - r - 1) [conf=1.000] | src: 'Hamming_code.txt::chunk_0 | In computer science and telecommunications, Hamming codes are a family of linear error-correcting codes.Hamming codes can detect one-and two-bit errors, or correct one-bit errors without detection of uncorrected errors.'
```

### 6. `triple repetition code --[has_minimum_distance]--> 3` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.850] (triple repetition code, has_minimum_distance, 3)
  [stored] (triple repetition code, is_a, Hamming code) [conf=1.000] | src: 'Hamming_code.txt::chunk_1 | This triple repetition code is a Hamming code with m = 2, since there are two parity bits, and 22 − 2 − 1 = 1 data bit.'
  [stored] (Hamming code, has_minimum_distance, 3) [conf=1.000] | src: 'Hamming_code.txt::chunk_4 | Hamming codes have a minimum distance of 3, which means that the decoder can detect and correct a single error, but it cannot distinguish a double bit error of some codeword from a single bit error of a different codeword.'
```

### 7. `triple repetition code --[has_minimum_distance]--> three` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.850] (triple repetition code, has_minimum_distance, three)
  [stored] (triple repetition code, is_a, Hamming code) [conf=1.000] | src: 'Hamming_code.txt::chunk_1 | This triple repetition code is a Hamming code with m = 2, since there are two parity bits, and 22 − 2 − 1 = 1 data bit.'
  [stored] (Hamming code, has_minimum_distance, three) [conf=1.000] | src: 'Hamming_code.txt::chunk_0 | Hamming codes are perfect codes, that is, they achieve the highest possible rate for codes with their block length and minimum distance of three.'
```

### 8. `triple repetition code --[has_rate]--> 1 - r / (2r - 1)` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.850` | Verdict: `[FALSE]`
```text
[derived: has_property_inheritance, d=1, conf=0.850] (triple repetition code, has_rate, 1 - r / (2r - 1))
  [stored] (triple repetition code, is_a, Hamming code) [conf=1.000] | src: 'Hamming_code.txt::chunk_1 | This triple repetition code is a Hamming code with m = 2, since there are two parity bits, and 22 − 2 − 1 = 1 data bit.'
  [stored] (Hamming code, has_rate, 1 - r / (2r - 1)) [conf=1.000] | src: 'Hamming_code.txt::chunk_0 | In computer science and telecommunications, Hamming codes are a family of linear error-correcting codes.Hamming codes can detect one-and two-bit errors, or correct one-bit errors without detection of uncorrected errors.'
```

### 9. `AVL tree --[has]--> root` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.825` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.825] (AVL tree, has, root)
  [stored] (AVL tree, is_a, tree) [conf=0.980] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
  [stored] (tree, has, root) [conf=0.970] | src: 'Data_structure.txt::chunk_1 | A tree consists of nodes connected by edges, with one node being the root and all other nodes forming subtrees.'
```

### 10. `B-tree --[has]--> root` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.825` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.825] (B-tree, has, root)
  [stored] (B-tree, is_a, tree) [conf=0.980] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
  [stored] (tree, has, root) [conf=0.970] | src: 'Data_structure.txt::chunk_1 | A tree consists of nodes connected by edges, with one node being the root and all other nodes forming subtrees.'
```

### 11. `binary tree --[has]--> root` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.825` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.825] (binary tree, has, root)
  [stored] (binary tree, is_a, tree) [conf=0.980] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
  [stored] (tree, has, root) [conf=0.970] | src: 'Data_structure.txt::chunk_1 | A tree consists of nodes connected by edges, with one node being the root and all other nodes forming subtrees.'
```

### 12. `trie --[has]--> root` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.825` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.825] (trie, has, root)
  [stored] (trie, is_a, tree) [conf=0.990] | src: 'Data_structure.txt::chunk_1 | A trie, or prefix tree, is a special type of tree used to efficiently retrieve strings.'
  [stored] (tree, has, root) [conf=0.970] | src: 'Data_structure.txt::chunk_1 | A tree consists of nodes connected by edges, with one node being the root and all other nodes forming subtrees.'
```

### 13. `array --[has]--> concurrent version` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.782` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.782] (array, has, concurrent version)
  [stored] (array, is_a, data structure) [conf=0.980] | src: 'Data_structure.txt::chunk_0 | There may be multiple concrete data structures for the same ADT, for example a linked list or a resizable array for the list ADT.'
  [stored] (data structure, has, concurrent version) [conf=0.920] | src: 'Data_structure.txt::chunk_2 | Many known data structures have concurrent versions which allow multiple computing threads to access a single concrete instance of a data structure simultaneously.'
```

### 14. `hash table --[has]--> concurrent version` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.782` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.782] (hash table, has, concurrent version)
  [stored] (hash table, is_a, data structure) [conf=0.990] | src: 'Data_structure.txt::chunk_1 | Hash tables, also known as hash maps, are data structures that provide fast retrieval of values based on keys.'
  [stored] (data structure, has, concurrent version) [conf=0.920] | src: 'Data_structure.txt::chunk_2 | Many known data structures have concurrent versions which allow multiple computing threads to access a single concrete instance of a data structure simultaneously.'
```

### 15. `FORTRAN --[has]--> built-in data structure support` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.765` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.765] (FORTRAN, has, built-in data structure support)
  [stored] (FORTRAN, is_a, high-level language) [conf=0.950] | src: 'Compiler.txt::chunk_2 | FORTRAN (Formula Translation) for engineering and science applications is considered to be one of the first implemented high-level languages and first optimizing compiler.'
  [stored] (high-level language, has, built-in data structure support) [conf=0.900] | src: 'Data_structure.txt::chunk_1 | On the other hand, many high-level programming languages and some higher-level assembly languages, such as MASM, have special syntax or other built-in support for certain data structures, such as records and arrays.'
```

### 16. `Superplan --[has]--> built-in data structure support` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.765` | Verdict: `[FALSE]`
```text
[derived: has_property_inheritance, d=1, conf=0.765] (Superplan, has, built-in data structure support)
  [stored] (Superplan, is_a, high-level language) [conf=0.990] | src: 'Compiler.txt::chunk_2 | Between 1949 and 1951, Heinz Rutishauser proposed Superplan, a high-level language and automatic translator.'
  [stored] (high-level language, has, built-in data structure support) [conf=0.900] | src: 'Data_structure.txt::chunk_1 | On the other hand, many high-level programming languages and some higher-level assembly languages, such as MASM, have special syntax or other built-in support for certain data structures, such as records and arrays.'
```

### 17. `array --[has]--> logical form` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.748` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.748] (array, has, logical form)
  [stored] (array, is_a, data structure) [conf=0.980] | src: 'Data_structure.txt::chunk_0 | There may be multiple concrete data structures for the same ADT, for example a linked list or a resizable array for the list ADT.'
  [stored] (data structure, has, logical form) [conf=0.880] | src: 'Data_structure.txt::chunk_0 | The data structure describes the representation of data in memory and how operations are carried out, while the ADT describes the logical form or algebraic structure of the data type—what operations are allowed and what results they produce—without describing how those operations are implemented.'
```

### 18. `array --[has]--> physical form` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.748` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.748] (array, has, physical form)
  [stored] (array, is_a, data structure) [conf=0.980] | src: 'Data_structure.txt::chunk_0 | There may be multiple concrete data structures for the same ADT, for example a linked list or a resizable array for the list ADT.'
  [stored] (data structure, has, physical form) [conf=0.880] | src: 'Data_structure.txt::chunk_0 | Some authors do not use the term "abstract data type" and simply refer to the logical and physical forms of the data structure.'
```

### 19. `hash table --[has]--> logical form` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.748` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.748] (hash table, has, logical form)
  [stored] (hash table, is_a, data structure) [conf=0.990] | src: 'Data_structure.txt::chunk_1 | Hash tables, also known as hash maps, are data structures that provide fast retrieval of values based on keys.'
  [stored] (data structure, has, logical form) [conf=0.880] | src: 'Data_structure.txt::chunk_0 | The data structure describes the representation of data in memory and how operations are carried out, while the ADT describes the logical form or algebraic structure of the data type—what operations are allowed and what results they produce—without describing how those operations are implemented.'
```

### 20. `hash table --[has]--> physical form` | Rule: `has_property_inheritance` | Depth: `1` | Conf: `0.748` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=1, conf=0.748] (hash table, has, physical form)
  [stored] (hash table, is_a, data structure) [conf=0.990] | src: 'Data_structure.txt::chunk_1 | Hash tables, also known as hash maps, are data structures that provide fast retrieval of values based on keys.'
  [stored] (data structure, has, physical form) [conf=0.880] | src: 'Data_structure.txt::chunk_0 | Some authors do not use the term "abstract data type" and simply refer to the logical and physical forms of the data structure.'
```

### 21. `heap --[has]--> root` | Rule: `has_property_inheritance` | Depth: `2` | Conf: `0.694` | Verdict: `[TRUE]`
```text
[derived: has_property_inheritance, d=2, conf=0.694] (heap, has, root)
  [stored] (heap, is_a, binary tree) [conf=0.960] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
  [derived: has_property_inheritance, d=1, conf=0.825] (binary tree, has, root)
    [stored] (binary tree, is_a, tree) [conf=0.980] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
    [stored] (tree, has, root) [conf=0.970] | src: 'Data_structure.txt::chunk_1 | A tree consists of nodes connected by edges, with one node being the root and all other nodes forming subtrees.'
```

### 22. `memory management unit --[part_of]--> computer` | Rule: `part_of_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: part_of_transitivity, d=1, conf=0.850] (memory management unit, part_of, computer)
  [stored] (memory management unit, part_of, CPU) [conf=1.000] | src: 'Computer_memory.txt::chunk_3 | Virtual memory is a system where physical memory is managed by the operating system typically with assistance from a memory management unit, which is part of many modern CPUs.'
  [stored] (CPU, part_of, computer) [conf=1.000] | src: 'Central_processing_unit.txt::chunk_0 | A central processing unit (CPU), also known as a central processor, main processor, or simply processor, is the primary processor in a computer.'
```

### 23. `reinforcement learning --[part_of]--> AI` | Rule: `part_of_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: part_of_transitivity, d=1, conf=0.850] (reinforcement learning, part_of, AI)
  [stored] (reinforcement learning, is_part_of, machine learning) [conf=1.000] | src: 'Machine_learning.txt::chunk_5 | Reinforcement learning is an area of machine learning concerned with how software agents ought to take actions in an environment to maximise some notion of cumulative reward.'
  [stored] (machine learning, is_part_of, AI) [conf=1.000] | src: 'Machine_learning.txt::chunk_0 | Machine learning (ML) is a process in the field of artificial intelligence where a computer system uses statistical algorithms, often neural networks, to encode underlying patterns from data and becomes able to generalize to unseen data, thus able to perform tasks without explicit programming or instructions.'
```

### 24. `array model --[is_a]--> data model` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.765` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.765] (array model, is_a, data model)
  [stored] (array model, is_type_of, database model) [conf=0.900] | src: 'Database.txt::chunk_20 | Array model'
  [stored] (database model, is_type_of, data model) [conf=0.990] | src: 'Database.txt::chunk_17 | Whereas the conceptual data model is (in theory at least) independent of the choice of database technology, the logical data model will be expressed in terms of a particular database model supported by the chosen DBMS.'
```

### 25. `AVL tree --[is_a]--> linked data structure` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.825` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.825] (AVL tree, is_a, linked data structure)
  [stored] (AVL tree, is_a, tree) [conf=0.980] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
  [stored] (tree, is_a, linked data structure) [conf=0.970] | src: 'Data_structure.txt::chunk_0 | In contrast, linked data structures (such as linked lists and trees) store addresses of related elements within their structure, enabling flexible memory usage and dynamic resizing.'
```

### 26. `B-tree --[is_a]--> linked data structure` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.825` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.825] (B-tree, is_a, linked data structure)
  [stored] (B-tree, is_a, tree) [conf=0.980] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
  [stored] (tree, is_a, linked data structure) [conf=0.970] | src: 'Data_structure.txt::chunk_0 | In contrast, linked data structures (such as linked lists and trees) store addresses of related elements within their structure, enabling flexible memory usage and dynamic resizing.'
```

### 27. `distributed hash table --[is_a]--> virtual network` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.816` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.816] (distributed hash table, is_a, virtual network)
  [stored] (distributed hash table, is_a, overlay network) [conf=0.960] | src: 'Computer_network.txt::chunk_9 | Another example of an overlay network is a distributed hash table, which maps keys to nodes in the network.'
  [stored] (overlay network, is_a, virtual network) [conf=0.980] | src: 'Computer_network.txt::chunk_9 | An overlay network is a virtual network that is built on top of another network.'
```

### 28. `document-oriented database --[is_a]--> non-relational database` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (document-oriented database, is_a, non-relational database)
  [stored] (document-oriented database, is_a, NoSQL database) [conf=1.000] | src: 'Database.txt::chunk_7 | Document-oriented databases are one of the main categories of NoSQL databases.'
  [stored] (NoSQL database, is_a, non-relational database) [conf=1.000] | src: 'Database.txt::chunk_0 | In the 2000s, non-relational databases became popular, collectively referred to as NoSQL, because they use different query languages.'
```

### 29. `DRAM --[is_a]--> semiconductor memory` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (DRAM, is_a, semiconductor memory)
  [stored] (DRAM, is_a, volatile memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Examples of volatile memory are dynamic random-access memory (DRAM) used for primary storage and static random-access memory (SRAM) used mainly for CPU cache.'
  [stored] (volatile memory, is_a, semiconductor memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Modern computer memory is implemented as semiconductor memory, where data is stored within memory cells built from MOS transistors and other components on an integrated circuit.'
```

### 30. `EEPROM --[is_a]--> semiconductor memory` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (EEPROM, is_a, semiconductor memory)
  [stored] (EEPROM, is_a, non-volatile memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Examples of non-volatile memory are flash memory and ROM, PROM, EPROM, and EEPROM memory.'
  [stored] (non-volatile memory, is_a, semiconductor memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Modern computer memory is implemented as semiconductor memory, where data is stored within memory cells built from MOS transistors and other components on an integrated circuit.'
```

### 31. `flash memory --[is_a]--> semiconductor memory` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (flash memory, is_a, semiconductor memory)
  [stored] (flash memory, is_a, non-volatile memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Examples of non-volatile memory are flash memory and ROM, PROM, EPROM, and EEPROM memory.'
  [stored] (non-volatile memory, is_a, semiconductor memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Modern computer memory is implemented as semiconductor memory, where data is stored within memory cells built from MOS transistors and other components on an integrated circuit.'
```

### 32. `FORTRAN --[is_a]--> formal language` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.807` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.807] (FORTRAN, is_a, formal language)
  [stored] (FORTRAN, is_a, high-level language) [conf=0.950] | src: 'Compiler.txt::chunk_2 | FORTRAN (Formula Translation) for engineering and science applications is considered to be one of the first implemented high-level languages and first optimizing compiler.'
  [stored] (high-level language, is_a, formal language) [conf=0.990] | src: 'Compiler.txt::chunk_1 | High-level languages are formal languages that are strictly defined by their syntax and semantics which form the high-level language architecture.'
```

### 33. `graph database --[is_a]--> non-relational database` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (graph database, is_a, non-relational database)
  [stored] (graph database, is_a, NoSQL database) [conf=1.000] | src: 'Database.txt::chunk_7 | A graph database is a kind of NoSQL database that uses graph structures with nodes, edges, and properties to represent and store information.'
  [stored] (NoSQL database, is_a, non-relational database) [conf=1.000] | src: 'Database.txt::chunk_0 | In the 2000s, non-relational databases became popular, collectively referred to as NoSQL, because they use different query languages.'
```

### 34. `heap --[is_a]--> tree` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.816` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.816] (heap, is_a, tree)
  [stored] (heap, is_a, binary tree) [conf=0.960] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
  [stored] (binary tree, is_a, tree) [conf=0.980] | src: 'Data_structure.txt::chunk_1 | Binary trees (particularly heaps), AVL trees, and B-trees are some popular types of trees.'
```

### 35. `linear regression --[is_a]--> supervised learning algorithm` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.807` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.807] (linear regression, is_a, supervised learning algorithm)
  [stored] (linear regression, is_form_of, regression) [conf=1.000] | src: 'Machine_learning.txt::chunk_9 | Its most common form is linear regression, where a single line is drawn to best fit the given data according to a mathematical criterion such as ordinary least squares.'
  [stored] (regression, is_a, supervised learning algorithm) [conf=0.950] | src: 'Machine_learning.txt::chunk_3 | Supervised learning algorithms build a mathematical model of a set of data that contains both the inputs and the desired outputs.'
```

### 36. `magnetic-core memory --[is_a]--> semiconductor memory` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[FALSE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (magnetic-core memory, is_a, semiconductor memory)
  [stored] (magnetic-core memory, is_a, non-volatile memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_1 | Efforts began in the late 1940s to find non-volatile memory.'
  [stored] (non-volatile memory, is_a, semiconductor memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Modern computer memory is implemented as semiconductor memory, where data is stored within memory cells built from MOS transistors and other components on an integrated circuit.'
```

### 37. `multivalue model --[is_a]--> data model` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.765` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.765] (multivalue model, is_a, data model)
  [stored] (multivalue model, is_type_of, database model) [conf=0.900] | src: 'Database.txt::chunk_20 | Multivalue model'
  [stored] (database model, is_type_of, data model) [conf=0.990] | src: 'Database.txt::chunk_17 | Whereas the conceptual data model is (in theory at least) independent of the choice of database technology, the logical data model will be expressed in terms of a particular database model supported by the chosen DBMS.'
```

### 38. `peer-to-peer network --[is_a]--> virtual network` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.807` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.807] (peer-to-peer network, is_a, virtual network)
  [stored] (peer-to-peer network, is_a, overlay network) [conf=0.950] | src: 'Computer_network.txt::chunk_9 | For example, many peer-to-peer networks are overlay networks.'
  [stored] (overlay network, is_a, virtual network) [conf=0.980] | src: 'Computer_network.txt::chunk_9 | An overlay network is a virtual network that is built on top of another network.'
```

### 39. `read-only memory --[is_a]--> semiconductor memory` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (read-only memory, is_a, semiconductor memory)
  [stored] (read-only memory, is_a, non-volatile memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_2 | Examples of non-volatile memory include read-only memory, flash memory, most types of magnetic computer storage devices (e.g. hard disk drives, floppy disks and magnetic tape), optical discs, and early computer storage methods such as magnetic drum, paper tape and punched cards.'
  [stored] (non-volatile memory, is_a, semiconductor memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Modern computer memory is implemented as semiconductor memory, where data is stored within memory cells built from MOS transistors and other components on an integrated circuit.'
```

### 40. `ReLU --[is_a]--> non-linear function` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (ReLU, is_a, non-linear function)
  [stored] (ReLU, is_a, activation function) [conf=1.000] | src: 'Neural_network__machine_learning.txt::chunk_2 | In 1969, Kunihiko Fukushima introduced the ReLU (rectified linear unit) activation function.'
  [stored] (activation function, is_a, non-linear function) [conf=1.000] | src: 'Neural_network__machine_learning.txt::chunk_0 | The "signal" is a real number, and the output of each neuron is computed by some non-linear function of the totality of its inputs, called the activation function.'
```

### 41. `ROM --[is_a]--> semiconductor memory` | Rule: `is_a_transitivity` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=1, conf=0.850] (ROM, is_a, semiconductor memory)
  [stored] (ROM, is_a, non-volatile memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Examples of non-volatile memory are flash memory and ROM, PROM, EPROM, and EEPROM memory.'
  [stored] (non-volatile memory, is_a, semiconductor memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Modern computer memory is implemented as semiconductor memory, where data is stored within memory cells built from MOS transistors and other components on an integrated circuit.'
```

### 42. `XML database --[is_a]--> non-relational database` | Rule: `is_a_transitivity` | Depth: `2` | Conf: `0.723` | Verdict: `[TRUE]`
```text
[derived: is_a_transitivity, d=2, conf=0.722] (XML database, is_a, non-relational database)
  [derived: is_a_transitivity, d=1, conf=0.850] (XML database, is_a, NoSQL database)
    [stored] (XML database, is_a, document-oriented database) [conf=1.000] | src: 'Database.txt::chunk_5 | XML databases are a type of structured document-oriented database that allows querying based on XML document attributes.'
    [stored] (document-oriented database, is_a, NoSQL database) [conf=1.000] | src: 'Database.txt::chunk_7 | Document-oriented databases are one of the main categories of NoSQL databases.'
  [stored] (NoSQL database, is_a, non-relational database) [conf=1.000] | src: 'Database.txt::chunk_0 | In the 2000s, non-relational databases became popular, collectively referred to as NoSQL, because they use different query languages.'
```

### 43. `black box --[contrasts_with]--> XAI` | Rule: `symmetric` | Depth: `1` | Conf: `0.807` | Verdict: `[TRUE]`
```text
[derived: symmetric, d=1, conf=0.807] (black box, contrasts_with, XAI)
  [stored] (XAI, contrasts_with, black box) [conf=0.950] | src: 'Machine_learning.txt::chunk_11 | The "black box theory" poses another yet significant challenge.'
```

### 44. `Complex Number Calculator --[connected_to]--> terminal at Dartmouth` | Rule: `symmetric` | Depth: `1` | Conf: `0.816` | Verdict: `[TRUE]`
```text
[derived: symmetric, d=1, conf=0.816] (Complex Number Calculator, connected_to, terminal at Dartmouth)
  [stored] (terminal at Dartmouth, connected_to, Complex Number Calculator) [conf=0.960] | src: 'Computer_network.txt::chunk_0 | The first computer network was created in 1940 when George Stibitz connected a terminal at Dartmouth to his Complex Number Calculator at Bell Labs in New York.'
```

### 45. `delay-line memory --[alternative_to]--> Selectron tube` | Rule: `symmetric` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: symmetric, d=1, conf=0.850] (delay-line memory, alternative_to, Selectron tube)
  [stored] (Selectron tube, alternative_to, delay-line memory) [conf=1.000] | src: 'Computer_memory.txt::chunk_0 | Two alternatives to the delay line, the Williams tube and Selectron tube, originated in 1946, both using electron beams in glass tubes as means of storage.'
```

### 46. `grade of service --[synonymous_with]--> network performance` | Rule: `symmetric` | Depth: `1` | Conf: `0.807` | Verdict: `[TRUE]`
```text
[derived: symmetric, d=1, conf=0.807] (grade of service, synonymous_with, network performance)
  [stored] (network performance, synonymous_with, grade of service) [conf=0.950] | src: 'Computer_network.txt::chunk_14 | In circuit-switched networks, network performance is synonymous with the grade of service.'
```

### 47. `multiplexer --[equivalent_to]--> three-state output group` | Rule: `symmetric` | Depth: `1` | Conf: `0.782` | Verdict: `[TRUE]`
```text
[derived: symmetric, d=1, conf=0.782] (multiplexer, equivalent_to, three-state output group)
  [stored] (three-state output group, equivalent_to, multiplexer) [conf=0.920] | src: 'Logic_gate.txt::chunk_3 | A group of three-state outputs driving a line with a suitable control circuit is basically equivalent to a multiplexer, which may be physically distributed over separate devices or plug-in cards.'
```

### 48. `object --[distinct_from]--> plain old data structure` | Rule: `symmetric` | Depth: `1` | Conf: `0.807` | Verdict: `[TRUE]`
```text
[derived: symmetric, d=1, conf=0.807] (object, distinct_from, plain old data structure)
  [stored] (plain old data structure, distinct_from, object) [conf=0.950] | src: 'Data_structure.txt::chunk_0 | In the context of object-oriented programming, records are known as plain old data structures to distinguish them from objects.'
```

### 49. `universal Turing machine --[equivalent_to]--> recurrent architecture with rational weight` | Rule: `symmetric` | Depth: `1` | Conf: `0.850` | Verdict: `[TRUE]`
```text
[derived: symmetric, d=1, conf=0.850] (universal Turing machine, equivalent_to, recurrent architecture with rational weight)
  [stored] (recurrent architecture with rational weight, equivalent_to, universal Turing machine) [conf=1.000] | src: 'Neural_network__machine_learning.txt::chunk_9 | A recurrent architecture with rational-valued weights (as opposed to full precision real number-valued weights) has the power of a universal Turing machine, using a finite number of neurons and linear connections.'
```

### 50. `X.75 --[interconnected_with]--> public data network` | Rule: `symmetric` | Depth: `1` | Conf: `0.816` | Verdict: `[FALSE]`
```text
[derived: symmetric, d=1, conf=0.816] (X.75, interconnected_with, public data network)
  [stored] (public data network, interconnected_with, X.75) [conf=0.960] | src: 'Computer_network.txt::chunk_2 | Public data networks in Europe, North America and Japan began using X.25 in the late 1970s and interconnected with X.75. This underlying infrastructure was used for expanding TCP/IP networks in the 1980s.'
```
