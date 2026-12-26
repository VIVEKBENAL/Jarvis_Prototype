"""Build and validate the 100-question Stage 2 benchmark from the 11 ingested corpus articles only.

Reads strictly from `data/corpus/*.txt` (excluding SOURCES.txt and omitted Operating_system.txt)
and never reads or queries any SQLite graph database.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

CORPUS_DIR = Path("data/corpus")
OMITTED_ARTICLES = frozenset({"SOURCES.txt", "Operating_system.txt"})
DEFAULT_OUTPUT_CSV = Path("data/benchmark_questions.csv")

# ---------------------------------------------------------------------------
# 50 single_fact questions (spread across all 11 ingested articles; no formulas)
# ---------------------------------------------------------------------------
SINGLE_FACT_ITEMS: list[dict[str, Any]] = [
    # Algorithm.txt (5)
    {
        "type": "single_fact",
        "article": "Algorithm.txt",
        "article_2": "",
        "question": "Which data compression patent held by Unisys is cited in debates criticizing software algorithm patents?",
        "answer": "LZW patent",
        "quote": "The patenting of software is controversial, and there are criticized patents involving algorithms, especially data compression algorithms, such as Unisys's LZW patent.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Algorithm.txt",
        "article_2": "",
        "question": "Which author described \"augrym stones\" used for place-value calculation in The Canterbury Tales?",
        "answer": "Geoffrey Chaucer",
        "quote": "By the time Geoffrey Chaucer wrote The Canterbury Tales in the late 14th century, he used a variant of the same word in describing augrym stones, stones used for place-value calculation.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Algorithm.txt",
        "article_2": "",
        "question": "Which 9th-century Arab mathematician described cryptanalysis by frequency analysis in A Manuscript On Deciphering Cryptographic Messages?",
        "answer": "Al-Kindi",
        "quote": "The first cryptographic algorithm for deciphering encrypted code was developed by Al-Kindi, a 9th-century Arab mathematician, in A Manuscript On Deciphering Cryptographic Messages. He gave the first description of cryptanalysis by frequency analysis, the earliest codebreaking algorithm.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Algorithm.txt",
        "article_2": "",
        "question": "Who developed the theory of abstract state machines (ASMs) as a formal characterization of sequential algorithms?",
        "answer": "Yuri Gurevich",
        "quote": "Yuri Gurevich developed the theory of abstract state machines (ASMs) as a formal characterization of sequential algorithms.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Algorithm.txt",
        "article_2": "",
        "question": "What evolutionary coding agent powered by large language models did Google DeepMind introduce in 2025 for algorithm discovery and optimization?",
        "answer": "AlphaEvolve",
        "quote": "In 2025, Google DeepMind introduced AlphaEvolve, an evolutionary coding agent powered by large language models for general-purpose algorithm discovery and optimization.",
        "quote_2": "",
    },
    # Central_processing_unit.txt (5)
    {
        "type": "single_fact",
        "article": "Central_processing_unit.txt",
        "article_2": "",
        "question": "On what exact date did the Manchester Baby run its first program?",
        "answer": "21 June 1948",
        "quote": "the Manchester Baby, which was a small-scale experimental stored-program computer, ran its first program on 21 June 1948 and the Manchester Mark 1 ran its first program during the night of 16–17 June 1949.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Central_processing_unit.txt",
        "article_2": "",
        "question": "What is the size of the IBM z13's L1 instruction cache?",
        "answer": "96 KiB",
        "quote": "Caches are generally sized in powers of two: 2, 8, 16 etc. KiB or MiB (for larger non-L1) sizes, although the IBM z13 has a 96 KiB L1 instruction cache.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Central_processing_unit.txt",
        "article_2": "",
        "question": "What was the first commercially available microprocessor, introduced in 1971?",
        "answer": "Intel 4004",
        "quote": "The first commercially available microprocessor, made in 1971, was the Intel 4004.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Central_processing_unit.txt",
        "article_2": "",
        "question": "Which video game console used the IBM PowerPC-based Xenon processor with extensive clock gating to lower power requirements?",
        "answer": "Xbox 360",
        "quote": "One notable CPU design that uses extensive clock gating is the IBM PowerPC-based Xenon used in the Xbox 360; this reduces the power requirements of the Xbox 360.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Central_processing_unit.txt",
        "article_2": "",
        "question": "Which CPU component translates logical addresses into physical RAM addresses and provides memory protection and paging?",
        "answer": "Memory management unit (MMU)",
        "quote": "Many microprocessors (in smartphones and desktop, laptop, server computers) have a memory management unit (MMU), translating logical addresses into physical RAM addresses, providing memory protection and paging abilities, useful for virtual memory.",
        "quote_2": "",
    },
    # Compiler.txt (5)
    {
        "type": "single_fact",
        "article": "Compiler.txt",
        "article_2": "",
        "question": "Who developed Backus–Naur form (BNF) used to define the syntax of Algol 60?",
        "answer": "John Backus",
        "quote": "Backus–Naur form (BNF) describes the syntax of \"sentences\" of a language. It was developed by John Backus and used for the syntax of Algol 60.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Compiler.txt",
        "article_2": "",
        "question": "Who led the Multics time-sharing operating system project from MIT?",
        "answer": "Fernando Corbató",
        "quote": "Multics (Multiplexed Information and Computing Service), a time-sharing operating system project, involved MIT, Bell Labs, General Electric (later Honeywell) and was led by Fernando Corbató from MIT.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Compiler.txt",
        "article_2": "",
        "question": "Who developed the Autocode compiler for the Manchester Mark I computer before September 1952?",
        "answer": "Alick Glennie",
        "quote": "1952, before September: An Autocode compiler developed by Alick Glennie for the Manchester Mark I computer at the University of Manchester is considered by some to be the first compiled programming language.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Compiler.txt",
        "article_2": "",
        "question": "Which program implemented a C++ front-end targeting the C84 language compiler?",
        "answer": "Cfront",
        "quote": "The Cfront program implemented a C++ front-end for C84 language compiler.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Compiler.txt",
        "article_2": "",
        "question": "Who started developing the Portable C Compiler (PCC) to support retargeting C compilers to new machines?",
        "answer": "Steve Johnson",
        "quote": "Steve Johnson started development of Portable C Compiler (PCC) to support retargeting of C compilers to new machines.",
        "quote_2": "",
    },
    # Computer_memory.txt (4)
    {
        "type": "single_fact",
        "article": "Computer_memory.txt",
        "article_2": "",
        "question": "Who invented the Williams tube, the first random-access computer memory?",
        "answer": "Fred Williams",
        "quote": "Using cathode ray tubes, Fred Williams invented the Williams tube, which was the first random-access computer memory.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Computer_memory.txt",
        "article_2": "",
        "question": "Who invented flash memory at Toshiba in the early 1980s?",
        "answer": "Fujio Masuoka",
        "quote": "Flash memory was invented by Fujio Masuoka at Toshiba in the early 1980s.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Computer_memory.txt",
        "article_2": "",
        "question": "Who invented programmable read-only memory (PROM) in 1956?",
        "answer": "Wen Tsing Chow",
        "quote": "Programmable read-only memory (PROM) was invented by Wen Tsing Chow in 1956, while working for the Arma Division of the American Bosch Arma Corporation.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Computer_memory.txt",
        "article_2": "",
        "question": "Which memory technology developed by J. Presper Eckert stored bits as sound waves propagating through mercury in a glass tube?",
        "answer": "Acoustic delay-line memory",
        "quote": "The next significant advance in computer memory came with acoustic delay-line memory, developed by J. Presper Eckert in the early 1940s. Through the construction of a glass tube filled with mercury and plugged at each end with a quartz crystal, delay lines could store bits of information in the form of sound waves propagating through the mercury",
        "quote_2": "",
    },
    # Computer_network.txt (5)
    {
        "type": "single_fact",
        "article": "Computer_network.txt",
        "article_2": "",
        "question": "At what transmission speed did AT&T's Bell 101 modem transmit digital data over unconditioned telephone lines in 1958?",
        "answer": "110 bits per second",
        "quote": "This was the first commercial modem for computers, released by AT&T Corporation in 1958. The modem allowed digital data to be transmitted over regular unconditioned telephone-lines at a speed of 110 bits per second (bit/s).",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Computer_network.txt",
        "article_2": "",
        "question": "Which Request for Comments (RFC) document contained the first Transmission Control Protocol (TCP) specification in 1974?",
        "answer": "RFC 675",
        "quote": "Later that year, Cerf, Yogen Dalal, and Carl Sunshine wrote the first Transmission Control Protocol (TCP) specification, RFC 675, coining the term Internet as a shorthand for internetworking.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Computer_network.txt",
        "article_2": "",
        "question": "Which protocol do service providers and large enterprises use on the Internet to exchange information about address-space reachability?",
        "answer": "Border Gateway Protocol (BGP)",
        "quote": "Service providers and large enterprises exchange information about the reachability of their address spaces through the Border Gateway Protocol (BGP), forming a redundant worldwide mesh of transmission paths.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Computer_network.txt",
        "article_2": "",
        "question": "Which IEEE 802.1 standard defines the port-based network access control protocol behind wireless access keys?",
        "answer": "IEEE 802.1X",
        "quote": "IEEE 802.1Q describes VLANs, and IEEE 802.1X defines a port-based network access control protocol, which forms the basis for the authentication mechanisms used in VLANs (but it is also found in WLANs) – it is what the home user sees when the user has to enter a \"wireless access key\".",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Computer_network.txt",
        "article_2": "",
        "question": "Which company created the Secure Socket Layer (SSL) standard in the mid-1990s?",
        "answer": "Netscape",
        "quote": "Netscape took the first shot at a new standard. At the time, the dominant web browser was Netscape Navigator. Netscape created a standard called secure socket layer (SSL).",
        "quote_2": "",
    },
    # Data_structure.txt (4)
    {
        "type": "single_fact",
        "article": "Data_structure.txt",
        "article_2": "",
        "question": "Which computer scientist stated that the choice of data structure almost always has a greater impact on efficiency than the choice of algorithm?",
        "answer": "Rob Pike",
        "quote": "Rob Pike has stated that the choice of data structure almost always has a greater impact on efficiency than the choice of algorithm, as the algorithm is often self-evident.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Data_structure.txt",
        "article_2": "",
        "question": "Which ordering principle do queue operations enqueue and dequeue follow?",
        "answer": "First In, First Out (FIFO)",
        "quote": "Queues have two main operations: enqueue (adds an element to the rear of the queue) and dequeue (removes an element from the front of the queue), which follow the First In, First Out (FIFO) principle.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Data_structure.txt",
        "article_2": "",
        "question": "In object-oriented programming, what are records called to distinguish them from objects?",
        "answer": "Plain old data structures",
        "quote": "In the context of object-oriented programming, records are known as plain old data structures to distinguish them from objects.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Data_structure.txt",
        "article_2": "",
        "question": "What alternative name is given to a trie, the special type of tree used to efficiently retrieve strings?",
        "answer": "Prefix tree",
        "quote": "A trie, or prefix tree, is a special type of tree used to efficiently retrieve strings.",
        "quote_2": "",
    },
    # Database.txt (5)
    {
        "type": "single_fact",
        "article": "Database.txt",
        "article_2": "",
        "question": "Who first proposed the relational database model in 1970?",
        "answer": "Edgar F. Codd",
        "quote": "The relational model, first proposed in 1970 by Edgar F. Codd, departed from this tradition by insisting that applications should search for data by content, rather than by following links.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Database.txt",
        "article_2": "",
        "question": "Who created the top-selling 1980s desktop database software dBASE?",
        "answer": "C. Wayne Ratliff",
        "quote": "C. Wayne Ratliff, the creator of dBASE, stated: \"dBASE was different from programs like BASIC, C, FORTRAN, and COBOL in that a lot of the dirty work had already been done.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Database.txt",
        "article_2": "",
        "question": "Which theorem states that a distributed system cannot simultaneously guarantee consistency, availability, and partition tolerance?",
        "answer": "CAP theorem",
        "quote": "according to the CAP theorem, it is impossible for a distributed system to simultaneously provide consistency, availability, and partition tolerance guarantees.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Database.txt",
        "article_2": "",
        "question": "Which organization authored the 1962 report cited by the Oxford English Dictionary as the first technical use of the term \"data-base\"?",
        "answer": "System Development Corporation",
        "quote": "The Oxford English Dictionary cites a 1962 report by the System Development Corporation of California as the first to use the term \"data-base\" in a specific technical sense.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Database.txt",
        "article_2": "",
        "question": "Which NoSQL graph database system is specifically cited as representing data with nodes and edges?",
        "answer": "Neo4j",
        "quote": "Some NoSQL databases, including graph databases such as Neo4j, represent data as nodes and edges to model relationships between entities.",
        "quote_2": "",
    },
    # Hamming_code.txt (4)
    {
        "type": "single_fact",
        "article": "Hamming_code.txt",
        "article_2": "",
        "question": "Which electromechanical Bell Labs computer was Richard Hamming using when weekend job restarts led him to invent Hamming codes?",
        "answer": "Bell Model V",
        "quote": "Richard Hamming, the inventor of Hamming codes, worked at Bell Labs in the late 1940s on the Bell Model V computer, an electromechanical relay-based machine with cycle times in seconds.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Hamming_code.txt",
        "article_2": "",
        "question": "What is the pattern of erroneous parity bits called that identifies which bit is in error in a Hamming code?",
        "answer": "Error syndrome",
        "quote": "The pattern of errors, called the error syndrome, identifies the bit in error.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Hamming_code.txt",
        "article_2": "",
        "question": "How wide was the punched paper tape fed into the Bell Model V computer?",
        "answer": "Seven-eighths of an inch",
        "quote": "Input was fed in on punched paper tape, seven-eighths of an inch wide, which had up to six holes per row.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Hamming_code.txt",
        "article_2": "",
        "question": "Which 1961 computer system popularized extended SECDED Hamming code in computer memory?",
        "answer": "IBM 7030 Stretch",
        "quote": "This extended Hamming code was popular in computer memory systems, starting with IBM 7030 Stretch in 1961, where it is known as SECDED (or SEC-DED, abbreviated from single error correction, double error detection).",
        "quote_2": "",
    },
    # Logic_gate.txt (4)
    {
        "type": "single_fact",
        "article": "Logic_gate.txt",
        "article_2": "",
        "question": "Which logical gate operation is sometimes referred to as Peirce's arrow?",
        "answer": "Logical NOR",
        "quote": "so the NAND logical operation is sometimes called Sheffer stroke; the logical NOR is sometimes called Peirce's arrow.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Logic_gate.txt",
        "article_2": "",
        "question": "In what year did Walther Bothe create the first modern electronic AND gate (coincidence circuit)?",
        "answer": "1924",
        "quote": "Walther Bothe, inventor of the coincidence circuit, got part of the 1954 Nobel Prize in physics, for the first modern electronic AND gate in 1924.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Logic_gate.txt",
        "article_2": "",
        "question": "From which U.S. military standard of the 1950s and 1960s does the \"distinctive shape\" logic gate symbol set originate?",
        "answer": "MIL-STD-806",
        "quote": "The \"distinctive shape\" set, based on traditional schematics, is used for simple drawings and derives from United States Military Standard MIL-STD-806 of the 1950s and 1960s.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Logic_gate.txt",
        "article_2": "",
        "question": "What does a high-impedance output state effectively mean for a three-state logic gate in a circuit?",
        "answer": "Disconnected from the circuit",
        "quote": "High impedance would mean that the output is effectively disconnected from the circuit.",
        "quote_2": "",
    },
    # Machine_learning.txt (5)
    {
        "type": "single_fact",
        "article": "Machine_learning.txt",
        "article_2": "",
        "question": "Who coined the term \"machine learning\" in 1959 while working at IBM?",
        "answer": "Arthur Samuel",
        "quote": "The term machine learning was coined in 1959 by Arthur Samuel, an IBM employee and pioneer in the field of computer gaming and artificial intelligence.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Machine_learning.txt",
        "article_2": "",
        "question": "Which experimental Raytheon learning machine of the early 1960s included a \"goof\" button to trigger reevaluation of wrong decisions?",
        "answer": "Cybertron",
        "quote": "By the early 1960s, an experimental \"learning machine\" with punched tape memory, called Cybertron, had been developed by Raytheon Company to analyse sonar signals, electrocardiograms, and speech patterns using rudimentary reinforcement learning. It was repetitively \"trained\" by a human operator/teacher to recognise patterns and equipped with a \"goof\" button to cause it to reevaluate incorrect decisions.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Machine_learning.txt",
        "article_2": "",
        "question": "Which program in 2016 became the first computer program to defeat a professional human Go player on a full-sized board without handicaps?",
        "answer": "AlphaGo",
        "quote": "In 2016, AlphaGo became the first computer program to defeat a professional human Go player without handicaps on a full-sized board, using deep neural networks and reinforcement learning.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Machine_learning.txt",
        "article_2": "",
        "question": "Who built the Model Inference System in Prolog in 1981 as the first implementation of inductive logic programming?",
        "answer": "Ehud Shapiro",
        "quote": "Gordon Plotkin and Ehud Shapiro laid the initial theoretical foundation for inductive machine learning in a logical setting. Shapiro built their first implementation (Model Inference System) in 1981: a Prolog program that inductively inferred logic programs from positive and negative examples.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Machine_learning.txt",
        "article_2": "",
        "question": "Which publisher released the first research book created using machine learning in 2019?",
        "answer": "Springer Nature",
        "quote": "In 2019 Springer Nature published the first research book created using machine learning.",
        "quote_2": "",
    },
    # Neural_network__machine_learning.txt (4)
    {
        "type": "single_fact",
        "article": "Neural_network__machine_learning.txt",
        "article_2": "",
        "question": "Who published the first deep learning multilayer perceptron trained by stochastic gradient descent in 1967?",
        "answer": "Shun'ichi Amari",
        "quote": "The first deep learning multilayer perceptron (MLP) trained by stochastic gradient descent was published in 1967 by Shun'ichi Amari.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Neural_network__machine_learning.txt",
        "article_2": "",
        "question": "Who proposed the \"neural history compressor\" in 1991 introducing self-supervised pre-training?",
        "answer": "Jürgen Schmidhuber",
        "quote": "In 1991, Jürgen Schmidhuber proposed the \"neural sequence chunker\" or \"neural history compressor\" which introduced self-supervised pre-training (the \"P\" in ChatGPT) and neural knowledge distillation.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Neural_network__machine_learning.txt",
        "article_2": "",
        "question": "Which CNN created by Yann LeCun and colleagues in 1989 recognized handwritten ZIP codes on mail?",
        "answer": "LeNet",
        "quote": "In 1989, Yann LeCun et al. created a CNN called LeNet for recognizing handwritten ZIP codes on mail. Training required 3 days.",
        "quote_2": "",
    },
    {
        "type": "single_fact",
        "article": "Neural_network__machine_learning.txt",
        "article_2": "",
        "question": "What component was added to Long Short-Term Memory (LSTM) in 1999 to complete the version that became the default RNN architecture?",
        "answer": "Forget gate",
        "quote": "This was not the ultimate version of LSTM, which required the forget gate, and was introduced in 1999. It became the default choice for RNN architecture.",
        "quote_2": "",
    },
]

# ---------------------------------------------------------------------------
# 35 multi_hop questions (each connects TWO separate passages across articles or non-adjacent lines)
# ---------------------------------------------------------------------------
MULTI_HOP_ITEMS: list[dict[str, Any]] = [
    # 1 (Compiler line 32 + line 39)
    {
        "type": "multi_hop",
        "article": "Compiler.txt",
        "article_2": "Compiler.txt",
        "question": "For which DEC computer model was the precursor language of the 1970 compiler that supplied the initial phase structure for PQC developed?",
        "answer": "DEC PDP-10",
        "quote": "BLISS (Basic Language for Implementation of System Software) was developed for a Digital Equipment Corporation (DEC) PDP-10 computer by W. A. Wulf's Carnegie Mellon University (CMU) research team. The CMU team went on to develop BLISS-11 compiler one year later in 1970.",
        "quote_2": "The effort discovered and designed the phase structure of the PQC. The BLISS-11 compiler provided the initial structure.",
    },
    # 2 (Computer_memory line 12 + Database line 23)
    {
        "type": "multi_hop",
        "article": "Computer_memory.txt",
        "article_2": "Database.txt",
        "question": "Which 1966 IBM database system grew out of Apollo program software written for the same computer family that introduced the SP95 SRAM chip?",
        "answer": "Information Management System (IMS)",
        "quote": "Commercial use of SRAM began in 1965, when IBM introduced their SP95 SRAM chip for the System/360 Model 95.",
        "quote_2": "IBM also had its own DBMS in 1966, known as Information Management System (IMS). IMS was a development of software written for the Apollo program on the System/360.",
    },
    # 3 (Database line 17 + Compiler line 27)
    {
        "type": "multi_hop",
        "article": "Database.txt",
        "article_2": "Compiler.txt",
        "question": "Which two earlier programming languages did the business language standardized by the organization housing Charles Bachman's Database Task Group draw upon?",
        "answer": "A-0 and FLOW-MATIC",
        "quote": "Charles Bachman, author of one such product, the Integrated Data Store (IDS), founded the Database Task Group within CODASYL, the group responsible for the creation and standardization of COBOL.",
        "quote_2": "1959: The Conference on Data Systems Language (CODASYL) initiated development of COBOL. The COBOL design drew on A-0 and FLOW-MATIC.",
    },
    # 4 (Algorithm line 15 + Computer_network line 3)
    {
        "type": "multi_hop",
        "article": "Algorithm.txt",
        "article_2": "Computer_network.txt",
        "question": "In what year did the Bell Labs engineer who built an experimental digital adder at home in 1937 create the first computer network?",
        "answer": "1940",
        "quote": "These led to the invention of the digital adding device by George Stibitz in 1937. While working in Bell Laboratories, he observed the \"burdensome\" use of mechanical calculators with gears, prompting him to create an experimental digital adder at home.",
        "quote_2": "The first computer network was created in 1940 when George Stibitz connected a terminal at Dartmouth to his Complex Number Calculator at Bell Labs in New York.",
    },
    # 5 (Algorithm line 13 + Logic_gate line 6)
    {
        "type": "multi_hop",
        "article": "Algorithm.txt",
        "article_2": "Logic_gate.txt",
        "question": "On what mechanical component were the logic gates of the 1837 computing machine for which Ada Lovelace designed the first computer algorithm based?",
        "answer": "Gears",
        "quote": "Lovelace designed the first algorithm intended for a computer, Babbage's analytical engine, the first real Turing-complete computer, more than the mechanical calculators of the time.",
        "quote_2": "The analytical engine devised by Charles Babbage in 1837 used mechanical logic gates based on gears.",
    },
    # 6 (Central_processing_unit line 15 + Compiler line 40)
    {
        "type": "multi_hop",
        "article": "Central_processing_unit.txt",
        "article_2": "Compiler.txt",
        "question": "Which U.S. Air Force Ada compiler project targeted the IBM series that followed System/360 using SSI ICs?",
        "answer": "Ada Integrated Environment (AIE)",
        "quote": "IBM's System/370, follow-on to the System/360, used SSI ICs rather than Solid Logic Technology discrete-transistor modules.",
        "quote_2": "Army and Navy worked on the Ada Language System (ALS) project targeted to DEC/VAX architecture while the Air Force started on the Ada Integrated Environment (AIE) targeted to IBM 370 series.",
    },
    # 7 (Data_structure line 2 + Compiler line 57)
    {
        "type": "multi_hop",
        "article": "Data_structure.txt",
        "article_2": "Compiler.txt",
        "question": "What compiler front-end data structure is typically backed by the hash table structure that compilers use to look up identifiers?",
        "answer": "Symbol table",
        "quote": "Relational databases commonly use B-tree indices for data retrieval, while compiler implementations usually use hash tables to look up identifiers.",
        "quote_2": "The front end analyzes the source code to build an internal representation of the program, called the intermediate representation (IR). It also manages the symbol table, a data structure mapping each symbol in the source code to associated information such as location, type and scope.",
    },
    # 8 (Machine_learning line 11 + Neural_network__machine_learning line 21)
    {
        "type": "multi_hop",
        "article": "Machine_learning.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "question": "Who published the modern form of the algorithm in a 1970 master's thesis whose mid-1980s reinvention drove the success of connectionist researchers including Geoffrey Hinton and David Rumelhart?",
        "answer": "Seppo Linnainmaa",
        "quote": "This subfield, termed \"connectionism\", was continued by researchers from other disciplines, including John Hopfield, David Rumelhart, and Geoffrey Hinton. Their main success came in the mid-1980s with the reinvention of backpropagation.",
        "quote_2": "In 1970, Seppo Linnainmaa published the modern form of backpropagation in his master's thesis (1970).",
    },
    # 9 (Algorithm line 13 + line 31)
    {
        "type": "multi_hop",
        "article": "Algorithm.txt",
        "article_2": "Algorithm.txt",
        "question": "How many instruction types are required for the computational completeness property that Babbage's analytical engine was the first real computer to possess?",
        "answer": "Four",
        "quote": "Lovelace designed the first algorithm intended for a computer, Babbage's analytical engine, the first real Turing-complete computer, more than the mechanical calculators of the time.",
        "quote_2": "Any algorithm can be computed by any Turing complete model. Turing completeness only requires four instruction types—conditional GOTO, unconditional GOTO, assignment, HALT.",
    },
    # 10 (Computer_network line 6 + line 11)
    {
        "type": "multi_hop",
        "article": "Computer_network.txt",
        "article_2": "Computer_network.txt",
        "question": "In what year did the computer network based on memos by the researcher who received the time-sharing concept in Paris in 1959 begin?",
        "answer": "1969",
        "quote": "Strachey passed the concept on to J. C. R. Licklider at the inaugural UNESCO Information Processing Conference in Paris that year.",
        "quote_2": "In 1962 and 1963, J. C. R. Licklider sent a series of memos to office colleagues discussing the concept of the \"Intergalactic Computer Network\", a computer network intended to allow general communications among computer users. This ultimately became the basis for the ARPANET, which began in 1969.",
    },
    # 11 (Computer_network line 13 + line 58)
    {
        "type": "multi_hop",
        "article": "Computer_network.txt",
        "article_2": "Computer_network.txt",
        "question": "Which Hawaiian packet-radio network inspired the wired LAN technology defined by IEEE 802.3?",
        "answer": "ALOHAnet",
        "quote": "That same year, Robert Metcalfe wrote a formal memo at Xerox PARC describing Ethernet, a local area networking system he created with David Boggs. It was inspired by the packet radio ALOHAnet, started by Norman Abramson and Franklin Kuo at the University of Hawaii in the late 1960s.",
        "quote_2": "Ethernet is a family of technologies used in wired LANs. It is described by a set of standards together called IEEE 802.3 published by the Institute of Electrical and Electronics Engineers.",
    },
    # 12 (Computer_network line 101 + Compiler line 38)
    {
        "type": "multi_hop",
        "article": "Computer_network.txt",
        "article_2": "Compiler.txt",
        "question": "In what year did the Department of Defense agency that developed ARPANET sponsor CMU's Production Quality Compiler-Compiler (PQCC) project?",
        "answer": "1970",
        "quote": "It is the successor of the Advanced Research Projects Agency Network (ARPANET) developed by DARPA of the United States Department of Defense.",
        "quote_2": "DARPA (Defense Advanced Research Projects Agency) sponsored a compiler project with Wulf's CMU research team in 1970. The Production Quality Compiler-Compiler PQCC design would produce a Production Quality Compiler (PQC) from formal definitions of source language and the target.",
    },
    # 13 (Hamming_code line 41 + Compiler line 95)
    {
        "type": "multi_hop",
        "article": "Hamming_code.txt",
        "article_2": "Compiler.txt",
        "question": "Which Xilinx hardware compiler is used to configure the family of programmable chips where the (72,64) Hamming code remains popular?",
        "answer": "XST (Xilinx Synthesis Tool)",
        "quote": "The (72,64) Hamming code is still popular in some hardware designs, including Xilinx FPGA families.",
        "quote_2": "An example of hardware compiler is XST, the Xilinx Synthesis Tool used for configuring FPGAs.",
    },
    # 14 (Logic_gate line 13 + Compiler line 93)
    {
        "type": "multi_hop",
        "article": "Logic_gate.txt",
        "article_2": "Compiler.txt",
        "question": "In what hardware configuration format do synthesis tools typically emit output when compiling Hardware Description Languages such as Verilog or VHDL?",
        "answer": "Netlist",
        "quote": "Today custom ICs and the field-programmable gate array are typically designed with Hardware Description Languages (HDL) such as Verilog or VHDL.",
        "quote_2": "Hardware compilers (also known as synthesis tools) are compilers which input is a hardware description language and which output is a description, in the form of a netlist or otherwise, of a hardware configuration.",
    },
    # 15 (Computer_memory line 2 + line 9)
    {
        "type": "multi_hop",
        "article": "Computer_memory.txt",
        "article_2": "Computer_memory.txt",
        "question": "With which 1953 computer was the non-volatile memory technology referenced by the archaic synonym \"core\" commercialized?",
        "answer": "Whirlwind I",
        "quote": "Archaic synonyms for main memory include core (for magnetic-core memory) and store.",
        "quote_2": "Magnetic-core memory allowed for memory recall after power loss. It was developed by Frederick W. Viehe and An Wang in the late 1940s, and improved by Jay Forrester and Jan A. Rajchman in the early 1950s, before being commercialized with the Whirlwind I computer in 1953.",
    },
    # 16 (Logic_gate line 20 + Computer_memory line 16)
    {
        "type": "multi_hop",
        "article": "Logic_gate.txt",
        "article_2": "Computer_memory.txt",
        "question": "For which part of a processor is the type of volatile RAM implemented with latching circuitry primarily used?",
        "answer": "CPU cache",
        "quote": "A storage element can be constructed by connecting several gates in a \"latch\" circuit. Latching circuitry is used in static random-access memory.",
        "quote_2": "Most modern semiconductor volatile memory is either static RAM (SRAM) or dynamic RAM (DRAM). DRAM dominates for desktop system memory. SRAM is used for CPU cache.",
    },
    # 17 (Central_processing_unit line 9 + Neural_network__machine_learning line 9)
    {
        "type": "multi_hop",
        "article": "Central_processing_unit.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "question": "Which two hardware functions remain unified in connectionist computing rather than separated as in EDVAC's eponymous architecture?",
        "answer": "Memory and processing",
        "quote": "While von Neumann is most often credited with the design of the stored-program computer because of his design of EDVAC, and the design became known as the von Neumann architecture",
        "quote_2": "Unlike the von Neumann model, connectionist computing does not separate memory and processing.",
    },
    # 18 (Neural_network__machine_learning line 121 + Machine_learning line 108)
    {
        "type": "multi_hop",
        "article": "Neural_network__machine_learning.txt",
        "article_2": "Machine_learning.txt",
        "question": "Since what year have Alphabet's custom Tensor Processing Unit chips been used as a component of cloud AI infrastructure?",
        "answer": "2016",
        "quote": "For example, Alphabet introduced custom chips (Tensor Processing Unit).",
        "quote_2": "Since their introduction in 2016, TPUs have become a key component of AI infrastructure, especially in cloud-based environments.",
    },
    # 19 (Machine_learning line 9 + Neural_network__machine_learning line 38)
    {
        "type": "multi_hop",
        "article": "Machine_learning.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "question": "Which paper introduced the attention-based architecture pioneered by Ashish Vaswani and colleagues in 2017?",
        "answer": "Attention Is All You Need",
        "quote": "In 2017, Ashish Vaswani and colleagues introduced the Transformer, a neural network architecture based primarily on attention rather than recurrence or convolution.",
        "quote_2": "This led to the modern transformer architecture in 2017 in \"Attention Is All You Need\".",
    },
    # 20 (Neural_network__machine_learning line 33 + Machine_learning line 107)
    {
        "type": "multi_hop",
        "article": "Neural_network__machine_learning.txt",
        "article_2": "Machine_learning.txt",
        "question": "According to an OpenAI estimate ending with AlphaZero, what was the compute doubling-time trendline starting from the October 2012 ImageNet competition winner?",
        "answer": "3.4 months",
        "quote": "In October 2012, AlexNet by Alex Krizhevsky, Ilya Sutskever, and Hinton won the large-scale ImageNet competition by a significant margin over shallow machine learning methods.",
        "quote_2": "OpenAI estimated the hardware compute used in the largest deep learning projects from AlexNet (2012) to AlphaZero (2017), and found a 300,000-fold increase in the amount of compute required, with a doubling-time trendline of 3.4 months.",
    },
    # 21 (Machine_learning line 6 + Neural_network__machine_learning line 25)
    {
        "type": "multi_hop",
        "article": "Machine_learning.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "question": "Which associative memory model did John Hopfield popularize in 1982 using the learning rule proposed in Donald Hebb's 1949 book?",
        "answer": "Hopfield network",
        "quote": "In 1949, Canadian psychologist Donald Hebb published the book The Organization of Behavior, in which he introduced a theoretical neural structure formed by certain interactions among nerve cells. The Hebbian theory of neuron interaction set the groundwork for how many machine learning algorithms work",
        "quote_2": "In 1972, Shun'ichi Amari proposed to modify the weights of an Ising model by Hebbian learning rule as a model of associative memory, adding in learning. This was popularized as the Hopfield network by John Hopfield (1982).",
    },
    # 22 (Neural_network__machine_learning line 22 + line 32)
    {
        "type": "multi_hop",
        "article": "Neural_network__machine_learning.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "question": "Who introduced the max-pooling CNN downsampling procedure later used by DanNet on GPUs in 2011?",
        "answer": "Kunihiko Fukushima",
        "quote": "Deep learning architectures for convolutional neural networks (CNNs) with convolutional layers and downsampling layers and weight replication began with the neocognitron introduced by Kunihiko Fukushima in 1979. Fukushima's CNN architecture also introduced max pooling, a popular downsampling procedure for CNNs.",
        "quote_2": "In 2011, DanNet, a CNN by Dan Ciresan, Ueli Meier, Jonathan Masci, Luca Maria Gambardella, and Schmidhuber achieved for the first time superhuman performance in a visual pattern recognition contest, outperforming traditional methods by a factor of 3. It then won more contests. They also showed how max-pooling CNNs on GPU improved performance.",
    },
    # 23 (Database line 37 + line 104)
    {
        "type": "multi_hop",
        "article": "Database.txt",
        "article_2": "Database.txt",
        "question": "Which standard XML query language is implemented by both IBM Db2 and the relational database founded by Larry Ellison that beat IBM to market in 1979?",
        "answer": "XQuery",
        "quote": "Larry Ellison's Oracle Database (or more simply, Oracle) started from a different chain, based on IBM's papers on System R. Though Oracle V1 implementations were completed in 1978, it was not until Oracle Version 2 when Ellison beat IBM to market in 1979.",
        "quote_2": "XQuery is a standard XML query language implemented by XML database systems such as MarkLogic and eXist, by relational databases with XML capability such as Oracle and Db2, and also by in-memory XML processors such as Saxon.",
    },
    # 24 (Database line 31 + line 38)
    {
        "type": "multi_hop",
        "article": "Database.txt",
        "article_2": "Database.txt",
        "question": "At which university did Michael Stonebraker co-lead the predecessor project whose lessons led to the primary database for the .org and .info registries?",
        "answer": "University of California, Berkeley",
        "quote": "Codd's paper inspired teams at various universities to research the subject, including one at University of California, Berkeley led by Eugene Wong and Michael Stonebraker, who started INGRES using funding that had already been allocated for a geographical database project",
        "quote_2": "Stonebraker went on to apply the lessons from INGRES to develop a new database, Postgres, which is now known as PostgreSQL. PostgreSQL is often used for global mission-critical applications (the .org and .info domain name registries use it as their primary data store, as do many large companies and financial institutions).",
    },
    # 25 (Database line 17 + line 23)
    {
        "type": "multi_hop",
        "article": "Database.txt",
        "article_2": "Database.txt",
        "question": "What 1973 Turing Award presentation popularized the term \"navigational\" associated with the founder of CODASYL's Database Task Group?",
        "answer": "The Programmer as Navigator",
        "quote": "Charles Bachman, author of one such product, the Integrated Data Store (IDS), founded the Database Task Group within CODASYL, the group responsible for the creation and standardization of COBOL.",
        "quote_2": "Both concepts later became known as navigational databases due to the way data was accessed: the term was popularized by Bachman's 1973 Turing Award presentation The Programmer as Navigator.",
    },
    # 26 (Data_structure line 11 + Algorithm line 34)
    {
        "type": "multi_hop",
        "article": "Data_structure.txt",
        "article_2": "Algorithm.txt",
        "question": "Which ordering principle governs the primary operations of the data structure commonly used alongside loops in iterative algorithms?",
        "answer": "Last In, First Out (LIFO)",
        "quote": "A stack has two primary operations: push (adds an element to the top of the stack) and pop (removes the topmost element from the stack), which follow the Last In, First Out (LIFO) principle.",
        "quote_2": "Iterative algorithms use repetitions such as loops or data structures like stacks to solve problems.",
    },
    # 27 (Algorithm line 24 + line 47)
    {
        "type": "multi_hop",
        "article": "Algorithm.txt",
        "article_2": "Algorithm.txt",
        "question": "What simpler variant of divide and conquer without a merge step is exemplified by the algorithm that outperforms sequential search on sorted lists?",
        "answer": "Prune and search (or decrease-and-conquer)",
        "quote": "For example, a binary search algorithm (with cost \u2060O(log\u2061n)\u2060) outperforms a sequential search (cost \u2060O(n)\u2060 ) when used for table lookups on sorted lists.",
        "quote_2": "In a simpler variant of divide and conquer called prune and search or decrease-and-conquer algorithm, which solves one smaller instance of itself, and does not require a merge step. An example of a prune and search algorithm is the binary search algorithm.",
    },
    # 28 (Logic_gate line 9 + Computer_memory line 11)
    {
        "type": "multi_hop",
        "article": "Logic_gate.txt",
        "article_2": "Computer_memory.txt",
        "question": "Which British organization's researchers proposed digital storage systems in 1965 using the complementary MOS logic invented at Fairchild in 1963?",
        "answer": "Royal Radar Establishment",
        "quote": "Both types were later combined and adapted into complementary MOS (CMOS) logic by Chih-Tang Sah and Frank Wanlass at Fairchild Semiconductor in 1963.",
        "quote_2": "In 1965, J. Wood and R. Ball of the Royal Radar Establishment proposed digital storage systems that use CMOS (complementary MOS) memory cells",
    },
    # 29 (Central_processing_unit line 9 + Logic_gate line 33)
    {
        "type": "multi_hop",
        "article": "Central_processing_unit.txt",
        "article_2": "Logic_gate.txt",
        "question": "What switching devices formed the logic gates of the electromechanical computer built prior to EDVAC whose architecture separates instruction and data storage?",
        "answer": "Electro-mechanical relays",
        "quote": "The so-called Harvard architecture of the Harvard Mark I, which was completed before EDVAC, also used a stored-program design using punched paper tape rather than electronic memory. The key difference between the two is that Harvard architecture separates the storage and treatment of CPU instructions and data",
        "quote_2": "Many early electromechanical digital computers, such as the Harvard Mark I, were built from relay logic gates, using electro-mechanical relays.",
    },
    # 30 (Logic_gate line 24 + Computer_memory line 10)
    {
        "type": "multi_hop",
        "article": "Logic_gate.txt",
        "article_2": "Computer_memory.txt",
        "question": "To which military customer did the manufacturer of the TTL 7400 logic-gate family first ship discrete semiconductor memory in 1961?",
        "answer": "United States Air Force",
        "quote": "For small-scale logic, designers now use prefabricated logic gates from families of devices such as the TTL 7400 series by Texas Instruments, the CMOS 4000 series by RCA, and their more recent descendants.",
        "quote_2": "Semiconductor memory made from discrete devices was first shipped by Texas Instruments to the United States Air Force in 1961.",
    },
    # 31 (Hamming_code line 3 + line 42)
    {
        "type": "multi_hop",
        "article": "Hamming_code.txt",
        "article_2": "Hamming_code.txt",
        "question": "What error-correcting code is the dual code of the binary linear code whose [7,4] variant encodes four data bits using three parity bits?",
        "answer": "Shortened Hadamard code (Simplex code)",
        "quote": "The parity-check matrix of a Hamming code is constructed by listing all columns of length r that are non-zero, which means that the dual code of the Hamming code is the shortened Hadamard code, also known as a Simplex code.",
        "quote_2": "In 1950, Hamming introduced the [7,4] Hamming code. It encodes four data bits into seven bits by adding three parity bits.",
    },
    # 32 (Algorithm line 1 + Machine_learning line 8)
    {
        "type": "multi_hop",
        "article": "Algorithm.txt",
        "article_2": "Machine_learning.txt",
        "question": "In which paper did the pioneer who used human descriptors like \"memory\", \"search\", and \"stimulus\" for machines propose testing whether machines can imitate human responses?",
        "answer": "Computing Machinery and Intelligence",
        "quote": "Using human characteristics as descriptors of machines in metaphorical ways was already practiced by Alan Turing with terms such as \"memory\", \"search\" and \"stimulus\".",
        "quote_2": "This follows Alan Turing's proposal in his paper \"Computing Machinery and Intelligence\", in which the question, \"Can machines think?\", is replaced by asking whether machines can convincingly imitate a human in its responses to human-posed questions.",
    },
    # 33 (Algorithm line 75 + Compiler line 56)
    {
        "type": "multi_hop",
        "article": "Algorithm.txt",
        "article_2": "Compiler.txt",
        "question": "Which C/C++ compiler exemplifying the modular front/middle/back-end design is built on the compiler infrastructure whose sorting library integrated AlphaDev's algorithms?",
        "answer": "Clang",
        "quote": "AlphaDev was reported to have discovered small sorting algorithms that outperformed previously known human benchmarks and were integrated into the LLVM standard C++ sorting library.",
        "quote_2": "Practical examples of this approach are the GNU Compiler Collection, Clang (LLVM-based C/C++ compiler), and the Amsterdam Compiler Kit, which have multiple front-ends, shared optimizations and multiple back-ends.",
    },
    # 34 (Central_processing_unit line 3 + line 49)
    {
        "type": "multi_hop",
        "article": "Central_processing_unit.txt",
        "article_2": "Central_processing_unit.txt",
        "question": "Which notable clockless (asynchronous) CPU was built to be compliant with the CPU architecture described as powering smartphones and tablets?",
        "answer": "AMULET",
        "quote": "ARM powers mobile devices such as smartphones and tablets, and is increasingly used in laptops.",
        "quote_2": "While somewhat uncommon, entire asynchronous CPUs have been built without using a global clock signal. Two notable examples of this are the ARM compliant AMULET and the MIPS R3000 compatible MiniMIPS.",
    },
    # 35 (Central_processing_unit line 67 + line 74)
    {
        "type": "multi_hop",
        "article": "Central_processing_unit.txt",
        "article_2": "Central_processing_unit.txt",
        "question": "What execution capability did Intel add to floating-point features in the microarchitecture that its later multi-core throughput designs resembled?",
        "answer": "Superscalar floating-point execution",
        "quote": "The Intel P5 Pentium had two superscalar ALUs which could accept one instruction per clock cycle each, but its FPU could not. Thus the P5 was integer superscalar but not floating point superscalar. Intel's successor to the P5 architecture, P6, added superscalar abilities to its floating-point features.",
        "quote_2": "This reversal of emphasis is evidenced by the proliferation of dual and more core processor designs and notably, Intel's newer designs resembling its less superscalar P6 architecture.",
    },
]

# ---------------------------------------------------------------------------
# 15 unanswerable questions (near-miss topics not answered anywhere in the 11 articles)
# ---------------------------------------------------------------------------
UNANSWERABLE_ITEMS: list[dict[str, Any]] = [
    {
        "type": "unanswerable",
        "article": "Algorithm.txt",
        "article_2": "",
        "question": "In what year was the Timsort hybrid sorting algorithm first published?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bTimsort\b",
    },
    {
        "type": "unanswerable",
        "article": "Algorithm.txt",
        "article_2": "",
        "question": "In what year did Edsger Dijkstra publish his shortest-path graph algorithm?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bDijkstra\b",
    },
    {
        "type": "unanswerable",
        "article": "Central_processing_unit.txt",
        "article_2": "",
        "question": "How many CPU cores does the Apple M3 Max microprocessor contain?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bM3 Max\b",
    },
    {
        "type": "unanswerable",
        "article": "Central_processing_unit.txt",
        "article_2": "",
        "question": "How does the Linux Completely Fair Scheduler (CFS) track process virtual runtime?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bCompletely Fair Scheduler\b",
    },
    {
        "type": "unanswerable",
        "article": "Compiler.txt",
        "article_2": "",
        "question": "In what year was LLVM version 1.0 officially released?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bLLVM (?:version )?1\.0\b",
    },
    {
        "type": "unanswerable",
        "article": "Compiler.txt",
        "article_2": "",
        "question": "Who originally created the Rust programming language at Mozilla Research?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\b(?:Graydon Hoare|Mozilla Research|Rust programming)\b",
    },
    {
        "type": "unanswerable",
        "article": "Computer_memory.txt",
        "article_2": "",
        "question": "What is the standard operating voltage of DDR5 SDRAM?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bDDR5\b",
    },
    {
        "type": "unanswerable",
        "article": "Computer_network.txt",
        "article_2": "",
        "question": "Which TCP port number is officially assigned by IANA for HTTPS traffic?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\b(?:443|IANA)\b",
    },
    {
        "type": "unanswerable",
        "article": "Data_structure.txt",
        "article_2": "",
        "question": "Who invented the probabilistic skip list data structure in 1989?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bskip list\b",
    },
    {
        "type": "unanswerable",
        "article": "Database.txt",
        "article_2": "",
        "question": "What default TCP port number does PostgreSQL listen on?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\b5432\b",
    },
    {
        "type": "unanswerable",
        "article": "Database.txt",
        "article_2": "",
        "question": "Who originally created the SQLite embedded database engine in 2000?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bSQLite\b",
    },
    {
        "type": "unanswerable",
        "article": "Hamming_code.txt",
        "article_2": "",
        "question": "In what year were Reed–Solomon error-correcting codes first published?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bReed.?Solomon\b",
    },
    {
        "type": "unanswerable",
        "article": "Logic_gate.txt",
        "article_2": "",
        "question": "How many independent NAND gates are housed inside a single Texas Instruments 7400 IC package?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\b7400\b.*\b(?:four|4|quad)\b",
    },
    {
        "type": "unanswerable",
        "article": "Machine_learning.txt",
        "article_2": "",
        "question": "In what year was scikit-learn version 1.0 released?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bscikit-learn (?:version )?1\.0\b",
    },
    {
        "type": "unanswerable",
        "article": "Neural_network__machine_learning.txt",
        "article_2": "",
        "question": "How many total parameters does OpenAI's GPT-3 language model have?",
        "answer": "Unanswerable",
        "quote": "",
        "quote_2": "",
        "_forbidden_probe": r"\bGPT-3\b",
    },
]

DEV_QUOTAS: dict[str, int] = {
    "single_fact": 15,
    "multi_hop": 10,
    "unanswerable": 5,
}


def load_ingested_articles(corpus_dir: Path = CORPUS_DIR) -> dict[str, str]:
    """Load strictly the 11 ingested .txt articles (no .db access)."""
    articles = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(corpus_dir.glob("*.txt"))
        if p.name not in OMITTED_ARTICLES
    }
    if len(articles) != 11:
        raise RuntimeError(f"Expected 11 ingested articles, found {len(articles)}: {sorted(articles)}")
    return articles


def _find_line_span(text: str, quote: str) -> tuple[int, int]:
    """Return 1-based (start_line, end_line) covering exact substring match of quote in text."""
    idx = text.find(quote)
    if idx == -1:
        return (-1, -1)
    start_line = text[:idx].count("\n") + 1
    end_line = text[: idx + len(quote)].count("\n") + 1
    return start_line, end_line


def validate_all_items(
    items: list[dict[str, Any]], articles: dict[str, str]
) -> None:
    """Validate counts, unique questions, exact verbatim quotes, separate multi-hop passages, and unanswerable safety."""
    assert len(items) == 100, f"Expected 100 items, got {len(items)}"
    type_counts = Counter(item["type"] for item in items)
    assert type_counts == {
        "single_fact": 50,
        "multi_hop": 35,
        "unanswerable": 15,
    }, f"Unexpected type counts: {type_counts}"

    seen_questions: set[str] = set()
    joined_corpus = "\n".join(articles.values())

    for idx, item in enumerate(items, start=1):
        q = item["question"].strip()
        assert q and q not in seen_questions, f"Duplicate or empty question #{idx}: {q!r}"
        seen_questions.add(q)

        # Avoid formulas / superscript artifacts in questions or answers
        assert "^" not in q and "2r -" not in q and "O(" not in q, f"Formula artifact in question #{idx}: {q}"

        qtype = item["type"]
        art1 = item["article"]
        art2 = item["article_2"]
        assert art1 in articles, f"Invalid article #{idx}: {art1!r}"

        if qtype == "single_fact":
            assert art2 == "", f"single_fact should have blank article_2 #{idx}"
            assert item["quote"], f"Missing quote on single_fact #{idx}"
            assert item["quote_2"] == "", f"single_fact should have blank quote_2 #{idx}"
            assert item["quote"] in articles[art1], (
                f"Quote NOT verbatim in {art1} for #{idx}: {item['quote']!r}"
            )
        elif qtype == "multi_hop":
            assert art2 in articles, f"Invalid article_2 #{idx}: {art2!r}"
            q1 = item["quote"]
            q2 = item["quote_2"]
            assert q1 and q2, f"Missing quote or quote_2 on multi_hop #{idx}"
            assert q1 != q2, f"Identical quotes on multi_hop #{idx}"
            assert q1 in articles[art1], (
                f"Quote 1 NOT verbatim in {art1} for #{idx}: {q1!r}"
            )
            assert q2 in articles[art2], (
                f"Quote 2 NOT verbatim in {art2} for #{idx}: {q2!r}"
            )
            if art1 == art2:
                s1, e1 = _find_line_span(articles[art1], q1)
                s2, e2 = _find_line_span(articles[art2], q2)
                gap = max(s2 - e1, s1 - e2)
                assert gap >= 2, (
                    f"Within-article multi_hop #{idx} quotes not from separated passages: "
                    f"{art1} lines {s1}-{e1} vs {s2}-{e2}"
                )
        elif qtype == "unanswerable":
            assert item["quote"] == "" and item["quote_2"] == ""
            probe = item.get("_forbidden_probe", "")
            assert probe, f"Missing forbidden probe on unanswerable #{idx}"
            assert re.search(probe, joined_corpus, re.IGNORECASE) is None, (
                f"Unanswerable probe {probe!r} unexpectedly matched corpus!"
            )


def build_and_export(
    *,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    seed: int = 42,
) -> dict[str, Any]:
    articles = load_ingested_articles()
    all_items = SINGLE_FACT_ITEMS + MULTI_HOP_ITEMS + UNANSWERABLE_ITEMS
    validate_all_items(all_items, articles)

    rng = random.Random(seed)
    by_type: dict[str, list[dict[str, Any]]] = {
        "single_fact": [],
        "multi_hop": [],
        "unanswerable": [],
    }
    for item in all_items:
        by_type[item["type"]].append(item)

    dev_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for qtype, group in by_type.items():
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_dev = DEV_QUOTAS[qtype]
        for row in shuffled[:n_dev]:
            dev_rows.append({**row, "split": "dev"})
        for row in shuffled[n_dev:]:
            test_rows.append({**row, "split": "test"})

    rng.shuffle(dev_rows)
    rng.shuffle(test_rows)
    ordered = dev_rows + test_rows

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "split",
        "type",
        "article",
        "article_2",
        "question",
        "answer",
        "quote",
        "quote_2",
        "verdict",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, item in enumerate(ordered, start=1):
            writer.writerow(
                {
                    "id": f"q{idx:03d}",
                    "split": item["split"],
                    "type": item["type"],
                    "article": item["article"],
                    "article_2": item["article_2"],
                    "question": item["question"],
                    "answer": item["answer"],
                    "quote": item["quote"],
                    "quote_2": item["quote_2"],
                    "verdict": "",
                }
            )

    # Re-read exported CSV from disk to verify every invariant end-to-end
    with output_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100
    assert all(r["verdict"] == "" for r in rows)

    split_type_counts = Counter((r["split"], r["type"]) for r in rows)
    article_hits = Counter()
    for r in rows:
        if r["type"] in {"single_fact", "multi_hop"}:
            article_hits[r["article"]] += 1
            if r["article_2"] and r["article_2"] != r["article"]:
                article_hits[r["article_2"]] += 1

    cross_article_mh = sum(
        1 for r in rows if r["type"] == "multi_hop" and r["article"] != r["article_2"]
    )
    same_article_mh = sum(
        1 for r in rows if r["type"] == "multi_hop" and r["article"] == r["article_2"]
    )

    return {
        "output_csv": str(output_csv),
        "total": len(rows),
        "seed": seed,
        "split_type_counts": {f"{k[0]}_{k[1]}": v for k, v in sorted(split_type_counts.items())},
        "article_coverage_answered": dict(sorted(article_hits.items())),
        "cross_article_multi_hop": cross_article_mh,
        "same_article_multi_hop": same_article_mh,
        "blank_verdict_count": sum(1 for r in rows if r["verdict"] == ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = build_and_export(output_csv=args.out, seed=args.seed)
    print(f"Exported {summary['total']} benchmark questions -> {summary['output_csv']}")
    print(f"Split/type counts (seed={summary['seed']}): {summary['split_type_counts']}")
    print(f"Multi-hop breakdown: cross-article={summary['cross_article_multi_hop']}, within-article={summary['same_article_multi_hop']}")
    print(f"Blank verdicts: {summary['blank_verdict_count']}/{summary['total']}")
    print(f"Answered article participation ({len(summary['article_coverage_answered'])}/11): {summary['article_coverage_answered']}")


if __name__ == "__main__":
    main()
