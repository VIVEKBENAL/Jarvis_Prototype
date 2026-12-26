"""Build data/benchmark_questions_v2.csv from AI-reviewed benchmark_questions_answered.csv.

Provenance note:
- Verdicts ("keep", "fix", "drop") in data/benchmark_questions_answered.csv were
  supplied by an AI assistant (Claude), not hand-checked by the project author.
- Every "keep" and "fix" row is preserved unchanged (including its verdict).
- Each "drop" row is replaced in the same split with a new multi_hop question
  designed solely from the 11 ingested article texts (no .db access), where:
  1. Passage 1 (article / quote) uniquely identifies the hidden bridge entity.
  2. The question never names the bridge entity and avoids Passage-2-only leaks.
  3. Passage 2 (article_2 / quote_2) provides the answer along with competing
     same-category decoys, so neither quote alone can give the answer.
  4. New replacement rows carry a blank verdict ("").
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
INPUT_CSV = ROOT / "data" / "benchmark_questions_answered.csv"
OUTPUT_CSV = ROOT / "data" / "benchmark_questions_v2.csv"

EXCLUDED_FILES = {"SOURCES.txt", "Operating_system.txt"}

FIELDNAMES = [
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


def load_corpus() -> dict[str, str]:
    articles: dict[str, str] = {}
    for path in sorted(CORPUS_DIR.glob("*.txt")):
        if path.name in EXCLUDED_FILES:
            continue
        articles[path.name] = path.read_text(encoding="utf-8")
    if len(articles) != 11:
        raise RuntimeError(f"Expected 11 ingested corpus articles, got {len(articles)}")
    return articles


# Replacement multi_hop items keyed by exact target id (preserving id and split).
# "bridge" is used only by the build-time non-leakage validator and is not written to CSV.
REPLACEMENTS: dict[str, dict[str, object]] = {
    # --- DEV REPLACEMENTS (5) ---
    "q011": {
        "article": "Logic_gate.txt",
        "article_2": "Logic_gate.txt",
        "bridge": "CMOS",
        "question": (
            "Which company produces a prefabricated small-scale logic-gate series based on "
            "the logic technology combined and adapted by Chih-Tang Sah and Frank Wanlass at "
            "Fairchild Semiconductor in 1963?"
        ),
        "answer": "RCA",
        "quote": (
            "Both types were later combined and adapted into complementary MOS (CMOS) logic by "
            "Chih-Tang Sah and Frank Wanlass at Fairchild Semiconductor in 1963."
        ),
        "quote_2": (
            "For small-scale logic, designers now use prefabricated logic gates from families of "
            "devices such as the TTL 7400 series by Texas Instruments, the CMOS 4000 series by "
            "RCA, and their more recent descendants."
        ),
    },
    "q016": {
        "article": "Compiler.txt",
        "article_2": "Database.txt",
        "bridge": "Multics",
        "question": (
            "Which implementation of the relational database model was written for the software "
            "project whose first few years used the Early PL/I (EPL) compiler?"
        ),
        "answer": "MRDS",
        "quote": (
            "For the first few years of the Multics project, a subset of the language could be "
            "compiled to assembly language with the Early PL/I (EPL) compiler by Doug McIlory "
            "and Bob Morris from Bell Labs."
        ),
        "quote_2": (
            "IBM itself did one test implementation of the relational model, PRTV, and a "
            "production one, Business System 12, both now discontinued. Honeywell wrote MRDS "
            "for Multics, and now there are two new implementations: Alphora Dataphor and Rel."
        ),
    },
    "q021": {
        "article": "Computer_network.txt",
        "article_2": "Computer_network.txt",
        "bridge": "ITU-T G.hn",
        "question": (
            "Which named congestion-control or congestion-avoidance mechanism is used in the "
            "networking technology that creates wired LANs over existing coaxial cables, "
            "telephone lines, and power lines?"
        ),
        "answer": "Contention-Free Transmission Opportunities (CFTXOPs)",
        "quote": (
            "Other networking technologies such as ITU-T G.hn also provide a way to create a "
            "wired LAN using existing wiring, such as coaxial cables, telephone lines, and "
            "power lines."
        ),
        "quote_2": (
            "Modern networks use congestion control, congestion avoidance and traffic control "
            "techniques where endpoints typically slow down or sometimes even stop transmission "
            "entirely when the network is congested to try to avoid congestive collapse. "
            "Specific techniques include: exponential backoff in protocols such as 802.11's "
            "CSMA/CA and the original Ethernet, window reduction in TCP, and fair queueing in "
            "devices such as routers.\n"
            "Another method to avoid the negative effects of network congestion is implementing "
            "quality of service priority schemes allowing selected traffic to bypass congestion. "
            "Priority schemes do not solve network congestion by themselves, but they help to "
            "alleviate the effects of congestion for critical services. A third method to avoid "
            "network congestion is the explicit allocation of network resources to specific flows. "
            "One example of this is the use of Contention-Free Transmission Opportunities "
            "(CFTXOPs) in the ITU-T G.hn home networking standard."
        ),
    },
    "q022": {
        "article": "Machine_learning.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "bridge": "AlexNet",
        "question": (
            "Who created the neural network architecture used as the starting model in OpenAI's "
            "300,000-fold hardware-compute growth estimate?"
        ),
        "answer": "Alex Krizhevsky, Ilya Sutskever, and Hinton",
        "quote": (
            "OpenAI estimated the hardware compute used in the largest deep learning projects "
            "from AlexNet (2012) to AlphaZero (2017), and found a 300,000-fold increase in the "
            "amount of compute required, with a doubling-time trendline of 3.4 months."
        ),
        "quote_2": (
            "In October 2012, AlexNet by Alex Krizhevsky, Ilya Sutskever, and Hinton won the "
            "large-scale ImageNet competition by a significant margin over shallow machine "
            "learning methods. Further incremental improvements included the VGG-16 network by "
            "Karen Simonyan and Andrew Zisserman and Google's Inceptionv3."
        ),
    },
    "q025": {
        "article": "Algorithm.txt",
        "article_2": "Algorithm.txt",
        "bridge": "Alan Turing",
        "question": (
            'In what years were the formalizations of "effective calculability" introduced by '
            'the pioneer who used human terms such as "memory", "search", and "stimulus" as '
            "machine metaphors?"
        ),
        "answer": "1936–37 and 1939",
        "quote": (
            "Using human characteristics as descriptors of machines in metaphorical ways was "
            'already practiced by Alan Turing with terms such as "memory", "search" and '
            '"stimulus".'
        ),
        "quote_2": (
            'Later formalizations were framed as attempts to define "effective calculability" or '
            '"effective method". Those formalizations included the Gödel–Herbrand–Kleene '
            "recursive functions of 1930, 1934 and 1935, Alonzo Church's lambda calculus of "
            "1936, Emil Post's Formulation 1 of 1936, and Alan Turing's Turing machines of "
            "1936–37 and 1939."
        ),
    },
    # --- TEST REPLACEMENTS (18) ---
    "q031": {
        "article": "Database.txt",
        "article_2": "Database.txt",
        "bridge": "Oracle",
        "question": (
            "Which specialized hardware-supported database product is associated with the company "
            "whose Version 2 relational database beat IBM to market in 1979?"
        ),
        "answer": "Exadata",
        "quote": (
            "Larry Ellison's Oracle Database (or more simply, Oracle) started from a different "
            "chain, based on IBM's papers on System R. Though Oracle V1 implementations were "
            "completed in 1978, it was not until Oracle Version 2 when Ellison beat IBM to "
            "market in 1979."
        ),
        "quote_2": (
            "Another approach to hardware support for database management was ICL's CAFS "
            "accelerator, a hardware disk controller with programmable search capabilities. In "
            "the long term, these efforts were generally unsuccessful because specialized "
            "database machines could not keep pace with the rapid development and progress of "
            "general-purpose computers. Thus most database systems nowadays are software systems "
            "running on general-purpose hardware, using general-purpose computer data storage. "
            "However, this idea is still pursued in certain applications by some companies like "
            "Netezza and Oracle (Exadata)."
        ),
    },
    "q036": {
        "article": "Neural_network__machine_learning.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "bridge": "Kunihiko Fukushima",
        "question": (
            "Which convolutional neural network (CNN) architecture was introduced by the "
            "creator of the ReLU activation function?"
        ),
        "answer": "Neocognitron",
        "quote": (
            "In 1969, Kunihiko Fukushima introduced the ReLU (rectified linear unit) activation "
            "function. ReLU is the most common activation function."
        ),
        "quote_2": (
            "Deep learning architectures for convolutional neural networks (CNNs) with "
            "convolutional layers and downsampling layers and weight replication began with the "
            "neocognitron introduced by Kunihiko Fukushima in 1979. Fukushima's CNN architecture "
            "also introduced max pooling, a popular downsampling procedure for CNNs. CNNs have "
            "become an essential tool for computer vision.\n"
            "The time delay neural network (TDNN) was introduced in 1987 by Alex Waibel to "
            "apply CNNs to phoneme recognition. It used convolutions, weight sharing, and "
            "backpropagation. In 1988, Wei Zhang applied a backpropagation-trained CNN to "
            "recognizing individual letters. In 1989, Yann LeCun et al. created a CNN called "
            "LeNet for recognizing handwritten ZIP codes on mail. Training required 3 days. In "
            "1990, Wei Zhang implemented a CNN on optical computing hardware. In 1991, a CNN was "
            "applied to medical image object segmentation and breast cancer detection in "
            "mammograms. LeNet-5 (1998), a 7-level CNN by Yann LeCun et al. that classifies "
            "hand-written digits, was applied by banks to recognize numbers on checks digitized "
            "in 32×32 pixel images."
        ),
    },
    "q044": {
        "article": "Computer_memory.txt",
        "article_2": "Central_processing_unit.txt",
        "bridge": "System/360",
        "question": (
            "How wide were the arithmetic logical unit data paths in the reduced-width models "
            "of the computer family whose Model 95 introduced the SP95 SRAM chip?"
        ),
        "answer": "8-bit",
        "quote": (
            "Commercial use of SRAM began in 1965, when IBM introduced their SP95 SRAM chip "
            "for the System/360 Model 95."
        ),
        "quote_2": (
            "A CPU can have internal data paths shorter than the word size to reduce size and "
            "cost. For example, even though the IBM System/360 instruction set architecture was a "
            "32-bit instruction set, the System/360 Model 30 and Model 40 had 8-bit data paths "
            "in the arithmetic logical unit, so that a 32-bit add required four cycles, one for "
            "each 8 bits of the operands, and, even though the Motorola 68000 series "
            "instruction set was a 32-bit instruction set, the Motorola 68000 and Motorola 68010 "
            "had 16-bit data paths in the arithmetic logical unit, so that a 32-bit add "
            "required two cycles."
        ),
    },
    "q049": {
        "article": "Neural_network__machine_learning.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "bridge": "Schmidhuber",
        "question": (
            "In what year did the developer of the linear-scaling fast weight controller publish "
            "the generative-modeling work discussed in the history of GANs?"
        ),
        "answer": "1991",
        "quote": (
            "Schmidhuber's fast weight controller (1992) scales linearly and was later shown to "
            "be equivalent to the unnormalized linear transformer."
        ),
        "quote_2": (
            "Generative adversarial networks (GANs) (Ian Goodfellow et al., 2014) became state "
            "of the art in generative modeling from 2014–2018. GAN was originally published in "
            '1991 by Schmidhuber, who called it "artificial curiosity": two neural networks '
            "contest with each other in the form of a zero-sum game, where one network's gain "
            "is the other network's loss. The first network is a generative model that models a "
            "probability distribution over output patterns. The second network learns by gradient "
            "descent to predict the reactions of the environment to these patterns. Excellent "
            "image quality was achieved by Nvidia's StyleGAN (2018) based on the Progressive GAN "
            "by Tero Karras et al. Here, the GAN generator is grown from small to large scale "
            "in a pyramidal fashion. Image generation by GAN reached popular success, and "
            "provoked discussions concerning deepfakes. Diffusion models (2015) eclipsed GANs "
            "in generative modeling thereafter, with systems such as DALL·E 2 (2022) and Stable "
            "Diffusion (2022)."
        ),
    },
    "q054": {
        "article": "Machine_learning.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "bridge": ("Walter Pitts and Warren McCulloch", "McCulloch and Pitts"),
        "question": (
            "In what year was the work cited in the origins of recurrent neural networks "
            "produced by the researchers who proposed the first mathematical model of neural "
            "networks?"
        ),
        "answer": "1943",
        "quote": (
            "Other researchers who have studied human cognitive systems contributed to the "
            "modern machine learning technologies as well, including  Walter Pitts and Warren "
            "McCulloch, who proposed the first mathematical model of neural networks including "
            "algorithms that mirror human thought processes."
        ),
        "quote_2": (
            "One source of RNN was statistical mechanics. In 1972, Shun'ichi Amari proposed to "
            "modify the weights of an Ising model by Hebbian learning rule as a model of "
            "associative memory, adding in learning. This was popularized as the Hopfield network "
            "by John Hopfield (1982). Another origin of RNN was neuroscience. The word "
            '"recurrent" is used to describe loop-like structures in anatomy. In 1901, Cajal '
            'observed "recurrent semicircles" in the cerebellar cortex. Hebb considered '
            '"reverberating circuit" as an explanation for short-term memory. The McCulloch and '
            "Pitts paper (1943) considered neural networks that contain cycles, and noted that "
            "the current activity of such networks can be affected by activity indefinitely far "
            "in the past."
        ),
    },
    "q055": {
        "article": "Logic_gate.txt",
        "article_2": "Neural_network__machine_learning.txt",
        "bridge": "Gottfried Wilhelm Leibniz",
        "question": (
            "In what year did the scholar whose binary number system was influenced by the "
            "ancient I Ching make his mathematical contribution cited in the history of "
            "backpropagation?"
        ),
        "answer": "1673",
        "quote": (
            "The binary number system was refined by Gottfried Wilhelm Leibniz (published in "
            "1705), influenced by the ancient I Ching's binary system."
        ),
        "quote_2": (
            "Backpropagation is an efficient application of the chain rule derived by Gottfried "
            'Wilhelm Leibniz in 1673 to networks of differentiable nodes. The terminology '
            '"back-propagating errors" was introduced in 1962 by Rosenblatt, but he did not '
            "describe how to implement this. Henry J. Kelley developed a precursor of "
            "backpropagation in 1960 in the context of control theory. In 1970, Seppo "
            "Linnainmaa published the modern form of backpropagation in his master's thesis "
            "(1970)."
        ),
    },
    "q056": {
        "article": "Computer_memory.txt",
        "article_2": "Computer_memory.txt",
        "bridge": "DRAM",
        "question": (
            "In what primary computer role does the class of modern semiconductor volatile memory "
            "first commercialized by the Intel 1103 IC chip dominate?"
        ),
        "answer": "Desktop system memory",
        "quote": (
            "In 1967, Dennard filed a patent for a single-transistor DRAM memory cell based on "
            "MOS technology. This led to the first commercial DRAM IC chip, the Intel 1103 in "
            "October 1970."
        ),
        "quote_2": (
            "Most modern semiconductor volatile memory is either static RAM (SRAM) or dynamic "
            "RAM (DRAM). DRAM dominates for desktop system memory. SRAM is used for CPU cache."
        ),
    },
    "q057": {
        "article": "Computer_network.txt",
        "article_2": "Computer_network.txt",
        "bridge": "Bob Kahn",
        "question": (
            "What is the title of the 1970s paper co-authored by the principal designer of the "
            "computer network that grew out of J. C. R. Licklider's 1962–1963 memos?"
        ),
        "answer": "A Protocol for Packet Network Intercommunication",
        "quote": (
            "In 1962 and 1963, J. C. R. Licklider sent a series of memos to office colleagues "
            'discussing the concept of the "Intergalactic Computer Network", a computer network '
            "intended to allow general communications among computer users. This ultimately "
            "became the basis for the ARPANET, which began in 1969. That year, the first four "
            "nodes of the ARPANET were connected using 50 kbit/s circuits between the University "
            "of California at Los Angeles, the Stanford Research Institute, the University of "
            "California, Santa Barbara, and the University of Utah. Designed principally by Bob "
            "Kahn, the network's routing, flow control, software design and network control were "
            "developed by the IMP team working for Bolt Beranek & Newman."
        ),
        "quote_2": (
            "In 1974, Vint Cerf and Bob Kahn published their seminal 1974 paper on "
            "internetworking, A Protocol for Packet Network Intercommunication. Later that year, "
            "Cerf, Yogen Dalal, and Carl Sunshine wrote the first Transmission Control Protocol "
            "(TCP) specification, RFC 675, coining the term Internet as a shorthand for "
            'internetworking. In July 1976, Metcalfe and Boggs published their paper '
            '"Ethernet: Distributed Packet Switching for Local Computer Networks" and in '
            "December 1977, together with Butler Lampson and Charles P. Thacker, they received "
            "U.S. patent 4063220A for their invention."
        ),
    },
    "q065": {
        "article": "Central_processing_unit.txt",
        "article_2": "Logic_gate.txt",
        "bridge": "combinational logic",
        "question": (
            "What determines the output of the class of logic circuit used to perform "
            "mathematical operations inside a CPU's arithmetic–logic unit (ALU)?"
        ),
        "answer": "Its present inputs",
        "quote": (
            "The actual mathematical operation for each instruction is performed by a "
            "combinational logic circuit within the CPU's processor known as the "
            "arithmetic–logic unit or ALU."
        ),
        "quote_2": (
            "When using any of these gate setups the overall system has memory; it is then "
            "called a sequential logic system since its output can be influenced by its previous "
            "state(s), i.e. by the sequence of input states.  In contrast, the output from "
            "combinational logic is purely a combination of its present inputs, unaffected by "
            "the previous input and output states."
        ),
    },
    "q071": {
        "article": "Central_processing_unit.txt",
        "article_2": "Central_processing_unit.txt",
        "bridge": "PowerPC",
        "question": (
            "Which modern SIMD specification is associated with the processor architecture of "
            "the clock-gated Xenon CPU?"
        ),
        "answer": "AltiVec (also known as VMX)",
        "quote": (
            "One notable CPU design that uses extensive clock gating is the IBM PowerPC-based "
            "Xenon used in the Xbox 360; this reduces the power requirements of the Xbox 360."
        ),
        "quote_2": (
            "Some of these early SIMD specifications – like HP's Multimedia Acceleration "
            "eXtensions (MAX) and Intel's MMX – were integer-only. This proved to be a "
            "significant impediment for some software developers, since many of the applications "
            "that benefit from SIMD primarily deal with floating-point numbers. Progressively, "
            "developers refined and remade these early designs into some of the common modern "
            "SIMD specifications, which are usually associated with one instruction set "
            "architecture (ISA). Some notable modern examples include Intel's Streaming SIMD "
            "Extensions (SSE) and the PowerPC-related AltiVec (also known as VMX)."
        ),
    },
    "q072": {
        "article": "Central_processing_unit.txt",
        "article_2": "Compiler.txt",
        "bridge": "370",
        "question": (
            "Which U.S. military compiler effort targeted the computer line that adopted SSI "
            "ICs rather than Solid Logic Technology discrete-transistor modules?"
        ),
        "answer": "Ada Integrated Environment (AIE)",
        "quote": (
            "IBM's System/370, follow-on to the System/360, used SSI ICs rather than Solid "
            "Logic Technology discrete-transistor modules."
        ),
        "quote_2": (
            "Initial Ada compiler development by the U.S. Military Services included the "
            "compilers in a complete integrated design environment along the lines of the "
            "STONEMAN document. Army and Navy worked on the Ada Language System (ALS) project "
            "targeted to DEC/VAX architecture while the Air Force started on the Ada Integrated "
            "Environment (AIE) targeted to IBM 370 series."
        ),
    },
    "q077": {
        "article": "Compiler.txt",
        "article_2": "Data_structure.txt",
        "bridge": "Pascal",
        "question": (
            "Besides one-dimensional and multi-dimensional arrays, which built-in aggregate "
            "data structures are supported by the early programming language explicitly designed "
            "for single-pass compilation?"
        ),
        "answer": "Records",
        "quote": (
            "Thus, partly driven by the resource limits of early systems, many early languages "
            "were specifically designed so that they could be compiled in one pass (e.g., "
            "Pascal)."
        ),
        "quote_2": (
            "For example, the C (a direct descendant of BCPL) and Pascal languages support "
            "structs and records, respectively, in addition to vectors (one-dimensional arrays) "
            "and multi-dimensional arrays."
        ),
    },
    "q083": {
        "article": "Compiler.txt",
        "article_2": "Compiler.txt",
        "bridge": "GCC",
        "question": (
            "Which Ada compiler shares its codebase with the compiler that was criticized for a "
            "long time for lacking powerful interprocedural optimizations?"
        ),
        "answer": "GNAT",
        "quote": (
            "The free software GCC was criticized for a long time for lacking powerful "
            "interprocedural optimizations, but it is changing in this respect."
        ),
        "quote_2": (
            "In the U. S., Verdix (later acquired by Rational) delivered the Verdix Ada "
            "Development System (VADS) to the Army. VADS provided a set of development tools "
            "including a compiler. Unix/VADS could be hosted on a variety of Unix platforms such "
            "as DEC Ultrix and the Sun 3/60 Solaris targeted to Motorola 68020 in an Army CECOM "
            "evaluation. There were soon many Ada compilers available that passed the Ada "
            "Validation tests. The Free Software Foundation GNU project developed the GNU "
            "Compiler Collection (GCC) which provides a core capability to support multiple "
            "languages and targets. The Ada version GNAT is one of the most widely used Ada "
            "compilers. GNAT is free but there is also commercial support, for example, AdaCore, "
            "was founded in 1994 to provide commercial software solutions for Ada. GNAT Pro "
            "includes the GNU GCC based GNAT with a tool suite to provide an integrated "
            "development environment."
        ),
    },
    "q086": {
        "article": "Central_processing_unit.txt",
        "article_2": "Logic_gate.txt",
        "bridge": "TTL",
        "question": (
            "Which earlier logic-gate family was replaced by the chip technology that companies "
            "such as Datapoint continued to use for processors until the early 1980s?"
        ),
        "answer": "Diode–transistor logic (DTL)",
        "quote": (
            "However, some companies continued to build processors out of bipolar "
            "transistor–transistor logic (TTL) chips because bipolar junction transistors were "
            "faster than MOS chips up until the 1970s (a few companies such as Datapoint "
            "continued to build processors out of TTL chips until the early 1980s)."
        ),
        "quote_2": (
            "The simplest family of logic gates uses bipolar transistors, and is called "
            "resistor–transistor logic (RTL). Unlike simple diode logic gates (which do not "
            "have a gain element), RTL gates can be cascaded indefinitely to produce more "
            "complex logic functions. RTL gates were used in early integrated circuits. For "
            "higher speed and better density, the resistors used in RTL were replaced by diodes "
            "resulting in diode–transistor logic (DTL). Transistor–transistor logic (TTL) then "
            "supplanted DTL."
        ),
    },
    "q088": {
        "article": "Central_processing_unit.txt",
        "article_2": "Compiler.txt",
        "bridge": "PDP-11",
        "question": (
            "Which Bell Labs programming language was used for the Unix implementation targeting "
            "the computer whose first LSI CPU contained only four integrated circuits?"
        ),
        "answer": "C",
        "quote": (
            "In stark contrast with its SSI and MSI predecessors, the first LSI implementation "
            "of the PDP-11 contained a CPU composed of only four LSI integrated circuits."
        ),
        "quote_2": (
            "Ritchie created a boot-strapping compiler for B and wrote Unics (Uniplexed "
            "Information and Computing Service) operating system for a PDP-7 in B. Unics "
            "eventually became spelled Unix.\n"
            "Bell Labs started the development and expansion of C based on B and BCPL. The BCPL "
            "compiler had been transported to Multics by Bell Labs and BCPL was a preferred "
            "language at Bell Labs. Initially, a front-end program to Bell Labs' B compiler was "
            "used while a C compiler was developed. In 1971, a new PDP-11 provided the "
            "resource to define extensions to B and rewrite the compiler. By 1973 the design of "
            "C language was essentially complete and the Unix kernel for a PDP-11 was rewritten "
            "in C."
        ),
    },
    "q089": {
        "article": "Computer_memory.txt",
        "article_2": "Central_processing_unit.txt",
        "bridge": "ENIAC",
        "question": (
            "Who designed the early electronic digital computer capable of storing 20 numbers of "
            "ten decimal digits in thousands of vacuum tubes?"
        ),
        "answer": "John Presper Eckert and John William Mauchly",
        "quote": (
            "The first electronic programmable digital computer, the ENIAC, using thousands of "
            "vacuum tubes, could perform simple calculations involving 20 numbers of ten decimal "
            "digits stored in the vacuum tubes."
        ),
        "quote_2": (
            "The idea of a stored-program computer had already been present in the design of "
            "John Presper Eckert and John William Mauchly's ENIAC, but was initially omitted so "
            "that it could be finished sooner. On June 30, 1945, before ENIAC was made, "
            "mathematician John von Neumann distributed a paper entitled First Draft of a Report "
            "on the EDVAC. It was the outline of a stored-program computer that would eventually "
            "be completed in August 1949. EDVAC was designed to perform a certain number of "
            "instructions (or operations) of various types. Significantly, the programs written "
            "for EDVAC were to be stored in high-speed computer memory rather than specified by "
            "the physical wiring of the computer. This overcame a severe limitation of ENIAC, "
            "which was the considerable time and effort required to reconfigure the computer to "
            "perform a new task. With von Neumann's design, the program that EDVAC ran could be "
            "changed simply by changing the contents of the memory."
        ),
    },
    "q093": {
        "article": "Logic_gate.txt",
        "article_2": "Compiler.txt",
        "bridge": "Konrad Zuse",
        "question": (
            "Which programming language was designed by the pioneer who built electromechanical "
            "logic gates for the Z1 computer?"
        ),
        "answer": "Plankalkül",
        "quote": (
            "Konrad Zuse designed and built electromechanical logic gates for his computer Z1 "
            "(from 1935 to 1938)."
        ),
        "quote_2": (
            "Between 1942 and 1945, Konrad Zuse designed the first (algorithmic) programming "
            'language for computers named Plankalkül ("Plan Calculus"). Zuse also envisioned a '
            'Planfertigungsgerät ("Plan assembly device") to automatically translate the '
            "mathematical formulation of a program into machine-readable punched film stock. "
            "While no implementation occurred until the 1970s, it presented concepts later seen "
            "in APL designed by Ken Iverson in the late 1950s. APL is a language for "
            "mathematical computations."
        ),
    },
    "q097": {
        "article": "Compiler.txt",
        "article_2": "Central_processing_unit.txt",
        "bridge": "Manchester Mark",
        "question": (
            "On what calendar date(s) did the computer for which Alick Glennie developed the "
            "Autocode compiler run its first program?"
        ),
        "answer": "16–17 June 1949",
        "quote": (
            "1952, before September: An Autocode compiler developed by Alick Glennie for the "
            "Manchester Mark I computer at the University of Manchester is considered by some to "
            "be the first compiled programming language."
        ),
        "quote_2": (
            "EDVAC was not the first stored-program computer; the Manchester Baby, which was a "
            "small-scale experimental stored-program computer, ran its first program on 21 June "
            "1948 and the Manchester Mark 1 ran its first program during the night of 16–17 "
            "June 1949."
        ),
    },
}


def line_span(text: str, sub: str) -> tuple[int, int]:
    """Return 1-indexed (start_line, end_line) of exact substring `sub` in `text`."""
    idx = text.find(sub)
    if idx == -1:
        raise ValueError(f"Substring not found verbatim: {sub!r}")
    start_line = text[:idx].count("\n") + 1
    end_line = start_line + sub.count("\n")
    return start_line, end_line


def main() -> None:
    articles = load_corpus()

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        orig_rows = list(csv.DictReader(f))

    if len(orig_rows) != 100:
        raise RuntimeError(f"Expected 100 rows in {INPUT_CSV}, got {len(orig_rows)}")

    drop_ids = {r["id"] for r in orig_rows if r["verdict"] == "drop"}
    if set(REPLACEMENTS.keys()) != drop_ids:
        missing = drop_ids - set(REPLACEMENTS.keys())
        extra = set(REPLACEMENTS.keys()) - drop_ids
        raise RuntimeError(f"Replacement key mismatch: missing={missing}, extra={extra}")

    v2_rows: list[dict[str, str]] = []
    counts_by_split_type: dict[tuple[str, str], int] = {}
    verdict_counts: dict[str, int] = {}
    replaced_info: list[tuple[str, str, str, str, str]] = []

    for orig in orig_rows:
        qid = orig["id"]
        split = orig["split"]
        verdict = orig["verdict"]

        if verdict in ("keep", "fix"):
            row = {k: orig[k] for k in FIELDNAMES}
        elif verdict == "drop":
            rep = REPLACEMENTS[qid]
            bridge_raw = rep["bridge"]
            if isinstance(bridge_raw, tuple):
                b1, b2 = bridge_raw
                bridge_terms = [str(b1), str(b2), "McCulloch", "Pitts"]
                bridge_display = f"{b1} / {b2}"
            else:
                b1 = b2 = str(bridge_raw)
                bridge_terms = [str(bridge_raw)]
                bridge_display = str(bridge_raw)

            question = str(rep["question"])
            answer = str(rep["answer"])
            quote = str(rep["quote"])
            quote_2 = str(rep["quote_2"])
            a1 = str(rep["article"])
            a2 = str(rep["article_2"])

            # Strictly verify non-leakage & separation constraints for every new row.
            q_low = question.lower()
            a_low = answer.lower()
            p1_low = quote.lower()
            p2_low = quote_2.lower()

            for bt in bridge_terms:
                if re.search(rf"(?<!\w){re.escape(bt.lower())}(?!\w)", q_low):
                    raise AssertionError(f"{qid}: bridge {bt!r} leaked into question!")
            if re.search(rf"(?<!\w){re.escape(a_low)}(?!\w)", q_low):
                raise AssertionError(f"{qid}: answer {answer!r} leaked into question!")
            if str(b1).lower() not in p1_low:
                raise AssertionError(f"{qid}: bridge {b1!r} missing from quote!")
            if str(b2).lower() not in p2_low:
                raise AssertionError(f"{qid}: bridge {b2!r} missing from quote_2!")
            # Ensure answer does NOT appear as whole token in quote 1
            if re.search(rf"(?<!\w){re.escape(a_low)}(?!\w)", p1_low):
                raise AssertionError(f"{qid}: whole-word answer {answer!r} leaked in quote 1!")

            # Check quote verbatim matches in article text
            s1, e1 = line_span(articles[a1], quote)
            s2, e2 = line_span(articles[a2], quote_2)
            if a1 == a2:
                # Require separated non-overlapping spans (at least 1 line gap between spans)
                gap = max(s1 - e2, s2 - e1)
                if gap < 2:
                    raise AssertionError(
                        f"{qid}: intra-article quotes too close ({a1} L{s1}-{e1} vs L{s2}-{e2})"
                    )

            row = {
                "id": qid,
                "split": split,
                "type": "multi_hop",
                "article": a1,
                "article_2": a2,
                "question": question,
                "answer": answer,
                "quote": quote,
                "quote_2": quote_2,
                "verdict": "",
            }
            replaced_info.append((qid, split, f"{a1}:L{s1}-{e1}", f"{a2}:L{s2}-{e2}", bridge_display))
        else:
            raise RuntimeError(f"Unexpected verdict {verdict!r} on {qid}")

        # Verify ALL quotes in final CSV verbatim against the 11 ingested articles
        qtype = row["type"]
        if qtype == "single_fact":
            if not row["article"] or row["article"] in EXCLUDED_FILES:
                raise AssertionError(f"{qid}: invalid article {row['article']!r}")
            line_span(articles[row["article"]], row["quote"])
        elif qtype == "multi_hop":
            if row["article"] in EXCLUDED_FILES or row["article_2"] in EXCLUDED_FILES:
                raise AssertionError(f"{qid}: excluded article used")
            line_span(articles[row["article"]], row["quote"])
            line_span(articles[row["article_2"]], row["quote_2"])
        elif qtype == "unanswerable":
            pass
        else:
            raise AssertionError(f"{qid}: unknown type {qtype!r}")

        counts_by_split_type[(row["split"], qtype)] = counts_by_split_type.get((row["split"], qtype), 0) + 1
        vkey = row["verdict"] if row["verdict"] else "<blank>"
        verdict_counts[vkey] = verdict_counts.get(vkey, 0) + 1
        v2_rows.append(row)

    # Check duplicate questions or duplicate answers across benchmark
    questions_seen: set[str] = set()
    for r in v2_rows:
        qn = re.sub(r"\s+", " ", r["question"].strip().lower())
        if qn in questions_seen:
            raise AssertionError(f"Duplicate question on {r['id']}: {r['question']}")
        questions_seen.add(qn)

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(v2_rows)

    print(f"Wrote {len(v2_rows)} rows to {OUTPUT_CSV}")
    print("Split x Type counts:")
    for k in sorted(counts_by_split_type):
        print(f"  {k}: {counts_by_split_type[k]}")
    print("Final verdict counts:", verdict_counts)
    print(f"Replaced {len(replaced_info)} drop rows:")
    for qid, sp, loc1, loc2, br in replaced_info:
        print(f"  {qid} ({sp:4s}) | P1={loc1:34s} | P2={loc2:42s} | bridge={br}")


if __name__ == "__main__":
    main()
