# Overnight queue review

[Established references and spatial controls](reference.md)

Completed jobs appear in queue order. AP changes against BCE use the same host, model settings, seed and supervised budget. Pilot runs are identified separately. The established references use different training histories and serve as benchmarks.

Completed records on DGX **29**, mirrored from mcr **113**.

## Registered compact scrolls

| Queue · job | Condition | Seed | Objective | Steps | Comparison set | Target | AP | Δ AP vs Argus-256 | Boundary AP | Local pair win | Δ local pair win vs BCE | Aligned minus shifted AP | Δ AP vs BCE |
|---|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| mcr · 0000 | seen-local-last2 | 0 | bce | 12000 | production | PHerc0841 | 0.3073 | -0.5435 | 0.5052 | 0.5169 | — | +0.0159 | — |
| mcr · 0000 | seen-local-last2 | 0 | bce | 12000 | production | PHerc1447 | 0.3267 | -0.3476 | 0.5014 | 0.4981 | — | +0.0002 | — |
| mcr · 0001 | seen-local-last2 | 0 | boundary | 12000 | production | PHerc0841 | 0.2984 | -0.5524 | 0.5046 | 0.5090 | -0.0079 | +0.0110 | -0.0089 |
| mcr · 0001 | seen-local-last2 | 0 | boundary | 12000 | production | PHerc1447 | 0.3200 | -0.3543 | 0.5018 | 0.4782 | -0.0198 | +0.0004 | -0.0067 |
| mcr · 0002 | seen-local-last2 | 1 | bce | 12000 | production | PHerc0841 | 0.2554 | -0.5953 | 0.5055 | 0.5058 | — | +0.0079 | — |
| mcr · 0002 | seen-local-last2 | 1 | bce | 12000 | production | PHerc1447 | 0.2996 | -0.3746 | 0.5013 | 0.5071 | — | +0.0026 | — |
| mcr · 0003 | seen-local-last2 | 1 | boundary | 12000 | production | PHerc0841 | 0.3033 | -0.5475 | 0.5029 | 0.4833 | -0.0225 | +0.0075 | +0.0479 |
| mcr · 0003 | seen-local-last2 | 1 | boundary | 12000 | production | PHerc1447 | 0.2788 | -0.3955 | 0.5014 | 0.4946 | -0.0125 | -0.0002 | -0.0208 |
| mcr · 0004 | seen-local-last2 | 2 | bce | 12000 | production | PHerc0841 | 0.2884 | -0.5624 | 0.5031 | 0.5135 | — | +0.0081 | — |
| mcr · 0004 | seen-local-last2 | 2 | bce | 12000 | production | PHerc1447 | 0.2706 | -0.4036 | 0.5016 | 0.4962 | — | -0.0002 | — |
| mcr · 0005 | seen-local-last2 | 2 | boundary | 12000 | production | PHerc0841 | 0.2937 | -0.5571 | 0.5010 | 0.4796 | -0.0338 | +0.0114 | +0.0053 |
| mcr · 0005 | seen-local-last2 | 2 | boundary | 12000 | production | PHerc1447 | 0.2617 | -0.4126 | 0.5019 | 0.5022 | +0.0060 | -0.0020 | -0.0090 |
| mcr · 0006 | unseen-local-last2 | 0 | bce | 12000 | production | PHerc0841 | 0.3169 | -0.5339 | 0.5054 | 0.5123 | — | +0.0143 | — |
| mcr · 0006 | unseen-local-last2 | 0 | bce | 12000 | production | PHerc1447 | 0.2809 | -0.3933 | 0.5006 | 0.4965 | — | +0.0032 | — |
| mcr · 0007 | unseen-local-last2 | 0 | boundary | 12000 | production | PHerc0841 | 0.3077 | -0.5431 | 0.5058 | 0.5046 | -0.0077 | +0.0103 | -0.0091 |
| mcr · 0007 | unseen-local-last2 | 0 | boundary | 12000 | production | PHerc1447 | 0.2957 | -0.3786 | 0.4988 | 0.4864 | -0.0101 | +0.0015 | +0.0147 |
| mcr · 0008 | unseen-local-last2 | 1 | bce | 12000 | production | PHerc0841 | 0.2703 | -0.5805 | 0.5055 | 0.5133 | — | +0.0016 | — |
| mcr · 0008 | unseen-local-last2 | 1 | bce | 12000 | production | PHerc1447 | 0.2847 | -0.3896 | 0.4998 | 0.5076 | — | -0.0039 | — |
| mcr · 0009 | unseen-local-last2 | 1 | boundary | 12000 | production | PHerc0841 | 0.2949 | -0.5559 | 0.5072 | 0.4998 | -0.0135 | +0.0049 | +0.0246 |
| mcr · 0009 | unseen-local-last2 | 1 | boundary | 12000 | production | PHerc1447 | 0.2740 | -0.4002 | 0.5021 | 0.4977 | -0.0099 | -0.0002 | -0.0106 |
| mcr · 0010 | unseen-local-last2 | 2 | bce | 12000 | production | PHerc0841 | 0.2270 | -0.6238 | 0.5063 | 0.5096 | — | +0.0036 | — |
| mcr · 0010 | unseen-local-last2 | 2 | bce | 12000 | production | PHerc1447 | 0.2686 | -0.4056 | 0.5014 | 0.4986 | — | -0.0019 | — |
| mcr · 0011 | unseen-local-last2 | 2 | boundary | 12000 | production | PHerc0841 | 0.2551 | -0.5956 | 0.5048 | 0.4996 | -0.0100 | +0.0085 | +0.0281 |
| mcr · 0011 | unseen-local-last2 | 2 | boundary | 12000 | production | PHerc1447 | 0.2598 | -0.4144 | 0.5021 | 0.4986 | +0.0000 | -0.0013 | -0.0088 |
| mcr · 0012 | seen-local-ct-last2 | 0 | bce | 48000 | production | PHerc0841 | 0.2836 | -0.5672 | 0.5046 | 0.5177 | — | +0.0105 | — |
| mcr · 0012 | seen-local-ct-last2 | 0 | bce | 48000 | production | PHerc1447 | 0.3181 | -0.3561 | 0.5032 | 0.4988 | — | -0.0032 | — |
| mcr · 0013 | seen-local-ct-last2 | 0 | boundary | 48000 | production | PHerc0841 | 0.2677 | -0.5831 | 0.5025 | 0.4940 | -0.0236 | +0.0120 | -0.0160 |
| mcr · 0013 | seen-local-ct-last2 | 0 | boundary | 48000 | production | PHerc1447 | 0.3127 | -0.3615 | 0.4989 | 0.4960 | -0.0029 | -0.0007 | -0.0054 |
| mcr · 0014 | seen-local-ct-last2 | 1 | bce | 48000 | production | PHerc0841 | 0.2407 | -0.6101 | 0.4950 | 0.4967 | — | -0.0005 | — |
| mcr · 0014 | seen-local-ct-last2 | 1 | bce | 48000 | production | PHerc1447 | 0.3137 | -0.3605 | 0.5013 | 0.4947 | — | +0.0029 | — |
| mcr · 0015 | seen-local-ct-last2 | 1 | boundary | 48000 | production | PHerc0841 | 0.2590 | -0.5918 | 0.5007 | 0.4990 | +0.0023 | +0.0040 | +0.0183 |
| mcr · 0015 | seen-local-ct-last2 | 1 | boundary | 48000 | production | PHerc1447 | 0.3047 | -0.3696 | 0.5023 | 0.5071 | +0.0123 | +0.0055 | -0.0090 |
| mcr · 0016 | seen-local-ct-last2 | 2 | bce | 48000 | production | PHerc0841 | 0.2789 | -0.5719 | 0.5036 | 0.5235 | — | +0.0100 | — |
| mcr · 0016 | seen-local-ct-last2 | 2 | bce | 48000 | production | PHerc1447 | 0.2762 | -0.3981 | 0.5023 | 0.4696 | — | +0.0008 | — |
| mcr · 0017 | seen-local-ct-last2 | 2 | boundary | 48000 | production | PHerc0841 | 0.2784 | -0.5724 | 0.5038 | 0.5321 | +0.0087 | +0.0092 | -0.0005 |
| mcr · 0017 | seen-local-ct-last2 | 2 | boundary | 48000 | production | PHerc1447 | 0.2645 | -0.4097 | 0.5010 | 0.4725 | +0.0029 | +0.0010 | -0.0116 |
| mcr · 0018 | seen-continued-local | 0 | bce | 48000 | production | PHerc0841 | 0.2577 | -0.5931 | 0.5026 | 0.5027 | — | -0.0011 | — |
| mcr · 0018 | seen-continued-local | 0 | bce | 48000 | production | PHerc1447 | 0.2751 | -0.3991 | 0.5000 | 0.4856 | — | -0.0026 | — |
| mcr · 0019 | seen-continued-local | 0 | boundary | 48000 | production | PHerc0841 | 0.2577 | -0.5931 | 0.5019 | 0.4817 | -0.0210 | -0.0014 | -0.0001 |
| mcr · 0019 | seen-continued-local | 0 | boundary | 48000 | production | PHerc1447 | 0.2771 | -0.3972 | 0.5007 | 0.4802 | -0.0054 | -0.0027 | +0.0020 |
| mcr · 0020 | seen-continued-local | 1 | bce | 48000 | production | PHerc0841 | 0.2270 | -0.6238 | 0.4966 | 0.4846 | — | -0.0057 | — |
| mcr · 0020 | seen-continued-local | 1 | bce | 48000 | production | PHerc1447 | 0.3217 | -0.3526 | 0.5040 | 0.5134 | — | +0.0046 | — |
| mcr · 0021 | seen-continued-local | 1 | boundary | 48000 | production | PHerc0841 | 0.2295 | -0.6213 | 0.4946 | 0.4779 | -0.0067 | -0.0053 | +0.0025 |
| mcr · 0021 | seen-continued-local | 1 | boundary | 48000 | production | PHerc1447 | 0.3193 | -0.3549 | 0.5036 | 0.5098 | -0.0036 | +0.0037 | -0.0023 |
| mcr · 0022 | seen-continued-local | 2 | bce | 48000 | production | PHerc0841 | 0.2783 | -0.5725 | 0.5008 | 0.5098 | — | +0.0045 | — |
| mcr · 0022 | seen-continued-local | 2 | bce | 48000 | production | PHerc1447 | 0.2829 | -0.3913 | 0.4992 | 0.4829 | — | -0.0027 | — |
| mcr · 0023 | seen-continued-local | 2 | boundary | 48000 | production | PHerc0841 | 0.2748 | -0.5760 | 0.5035 | 0.5211 | +0.0113 | +0.0032 | -0.0035 |
| mcr · 0023 | seen-continued-local | 2 | boundary | 48000 | production | PHerc1447 | 0.2806 | -0.3936 | 0.5001 | 0.4988 | +0.0159 | -0.0029 | -0.0023 |
| mcr · 0024 | unseen-local-ct-last2 | 0 | bce | 48000 | production | PHerc0841 | 0.2755 | -0.5753 | 0.5019 | 0.4931 | — | +0.0055 | — |
| mcr · 0024 | unseen-local-ct-last2 | 0 | bce | 48000 | production | PHerc1447 | 0.2973 | -0.3770 | 0.4991 | 0.5076 | — | +0.0026 | — |
| mcr · 0025 | unseen-local-ct-last2 | 0 | boundary | 48000 | production | PHerc0841 | 0.2771 | -0.5737 | 0.4990 | 0.4900 | -0.0031 | +0.0069 | +0.0016 |
| mcr · 0025 | unseen-local-ct-last2 | 0 | boundary | 48000 | production | PHerc1447 | 0.3006 | -0.3736 | 0.5001 | 0.5011 | -0.0065 | +0.0041 | +0.0033 |
| mcr · 0026 | unseen-local-ct-last2 | 1 | bce | 48000 | production | PHerc0841 | 0.2424 | -0.6084 | 0.5005 | 0.5027 | — | +0.0036 | — |
| mcr · 0026 | unseen-local-ct-last2 | 1 | bce | 48000 | production | PHerc1447 | 0.2792 | -0.3951 | 0.5006 | 0.5027 | — | -0.0017 | — |
| mcr · 0027 | unseen-local-ct-last2 | 1 | boundary | 48000 | production | PHerc0841 | 0.2300 | -0.6208 | 0.5059 | 0.5063 | +0.0037 | -0.0044 | -0.0123 |
| mcr · 0027 | unseen-local-ct-last2 | 1 | boundary | 48000 | production | PHerc1447 | 0.3050 | -0.3692 | 0.5026 | 0.4995 | -0.0032 | +0.0046 | +0.0258 |
| mcr · 0028 | unseen-local-ct-last2 | 2 | bce | 48000 | production | PHerc0841 | 0.2601 | -0.5907 | 0.5028 | 0.5133 | — | +0.0080 | — |
| mcr · 0028 | unseen-local-ct-last2 | 2 | bce | 48000 | production | PHerc1447 | 0.2679 | -0.4063 | 0.4994 | 0.4924 | — | -0.0020 | — |
| mcr · 0029 | unseen-local-ct-last2 | 2 | boundary | 48000 | production | PHerc0841 | 0.2409 | -0.6099 | 0.5010 | 0.4887 | -0.0246 | +0.0029 | -0.0192 |
| mcr · 0029 | unseen-local-ct-last2 | 2 | boundary | 48000 | production | PHerc1447 | 0.2630 | -0.4113 | 0.4997 | 0.4902 | -0.0022 | -0.0034 | -0.0050 |
| mcr · 0030 | seen-multiresolution-last2 | 0 | bce | 48000 | production | PHerc0841 | 0.2804 | -0.5704 | 0.5068 | 0.5263 | — | +0.0120 | — |
| mcr · 0030 | seen-multiresolution-last2 | 0 | bce | 48000 | production | PHerc1447 | 0.3135 | -0.3607 | 0.5013 | 0.4930 | — | -0.0024 | — |
| mcr · 0031 | seen-multiresolution-last2 | 0 | boundary | 48000 | production | PHerc0841 | 0.2851 | -0.5657 | 0.5075 | 0.4971 | -0.0292 | +0.0134 | +0.0046 |
| mcr · 0031 | seen-multiresolution-last2 | 0 | boundary | 48000 | production | PHerc1447 | 0.3293 | -0.3449 | 0.5023 | 0.4995 | +0.0065 | +0.0033 | +0.0158 |
| mcr · 0032 | seen-multiresolution-last2 | 1 | bce | 48000 | production | PHerc0841 | 0.2461 | -0.6047 | 0.4985 | 0.4975 | — | +0.0008 | — |
| mcr · 0032 | seen-multiresolution-last2 | 1 | bce | 48000 | production | PHerc1447 | 0.3094 | -0.3648 | 0.5030 | 0.5046 | — | +0.0007 | — |
| mcr · 0033 | seen-multiresolution-last2 | 1 | boundary | 48000 | production | PHerc0841 | 0.2706 | -0.5802 | 0.5031 | 0.5158 | +0.0183 | +0.0036 | +0.0245 |
| mcr · 0033 | seen-multiresolution-last2 | 1 | boundary | 48000 | production | PHerc1447 | 0.2878 | -0.3864 | 0.5022 | 0.5043 | -0.0004 | -0.0018 | -0.0216 |
| mcr · 0034 | seen-multiresolution-last2 | 2 | bce | 48000 | production | PHerc0841 | 0.3011 | -0.5497 | 0.5024 | 0.5260 | — | +0.0115 | — |
| mcr · 0034 | seen-multiresolution-last2 | 2 | bce | 48000 | production | PHerc1447 | 0.2688 | -0.4055 | 0.5005 | 0.4810 | — | -0.0005 | — |
| mcr · 0035 | seen-multiresolution-last2 | 2 | boundary | 48000 | production | PHerc0841 | 0.2893 | -0.5615 | 0.5100 | 0.5129 | -0.0131 | +0.0093 | -0.0119 |
| mcr · 0035 | seen-multiresolution-last2 | 2 | boundary | 48000 | production | PHerc1447 | 0.2631 | -0.4112 | 0.4999 | 0.4838 | +0.0027 | -0.0032 | -0.0057 |
| mcr · 0036 | fresh_both-local-40k-ssl | 3 | bce | 48000 | production | PHerc0841 | 0.2261 | -0.6247 | 0.4990 | 0.4967 | — | -0.0033 | — |
| mcr · 0036 | fresh_both-local-40k-ssl | 3 | bce | 48000 | production | PHerc1447 | 0.2760 | -0.3982 | 0.4978 | 0.4685 | — | -0.0017 | — |
| mcr · 0037 | fresh_both-local-40k-ssl | 3 | boundary | 48000 | production | PHerc0841 | 0.2205 | -0.6303 | 0.4986 | 0.4812 | -0.0156 | -0.0023 | -0.0055 |
| mcr · 0037 | fresh_both-local-40k-ssl | 3 | boundary | 48000 | production | PHerc1447 | 0.2857 | -0.3885 | 0.4960 | 0.4720 | +0.0035 | -0.0016 | +0.0097 |
| mcr · 0038 | fresh_both-local-40k-ssl | 4 | bce | 48000 | production | PHerc0841 | 0.2562 | -0.5946 | 0.4986 | 0.5077 | — | +0.0011 | — |
| mcr · 0038 | fresh_both-local-40k-ssl | 4 | bce | 48000 | production | PHerc1447 | 0.2923 | -0.3819 | 0.5006 | 0.4880 | — | +0.0024 | — |
| mcr · 0039 | fresh_both-local-40k-ssl | 4 | boundary | 48000 | production | PHerc0841 | 0.2486 | -0.6022 | 0.4976 | 0.4948 | -0.0129 | +0.0017 | -0.0076 |
| mcr · 0039 | fresh_both-local-40k-ssl | 4 | boundary | 48000 | production | PHerc1447 | 0.2877 | -0.3866 | 0.5026 | 0.5047 | +0.0167 | +0.0020 | -0.0047 |
| mcr · 0040 | fresh_both-local-40k-ssl | 5 | bce | 48000 | production | PHerc0841 | 0.2609 | -0.5899 | 0.5003 | 0.4869 | — | +0.0012 | — |
| mcr · 0040 | fresh_both-local-40k-ssl | 5 | bce | 48000 | production | PHerc1447 | 0.3018 | -0.3724 | 0.4987 | 0.4991 | — | +0.0006 | — |
| mcr · 0041 | fresh_both-local-40k-ssl | 5 | boundary | 48000 | production | PHerc0841 | 0.2682 | -0.5826 | 0.5004 | 0.4798 | -0.0071 | +0.0007 | +0.0073 |
| mcr · 0041 | fresh_both-local-40k-ssl | 5 | boundary | 48000 | production | PHerc1447 | 0.3182 | -0.3561 | 0.4994 | 0.4983 | -0.0009 | +0.0008 | +0.0163 |
| mcr · 0042 | unseen-continued-local | 0 | bce | 48000 | production | PHerc0841 | 0.1901 | -0.6607 | 0.4968 | 0.4723 | — | +0.0000 | — |
| mcr · 0042 | unseen-continued-local | 0 | bce | 48000 | production | PHerc1447 | 0.2982 | -0.3761 | 0.5042 | 0.4979 | — | +0.0043 | — |
| mcr · 0043 | unseen-continued-local | 0 | boundary | 48000 | production | PHerc0841 | 0.1906 | -0.6602 | 0.4981 | 0.4775 | +0.0052 | +0.0000 | +0.0005 |
| mcr · 0043 | unseen-continued-local | 0 | boundary | 48000 | production | PHerc1447 | 0.3056 | -0.3686 | 0.5037 | 0.5001 | +0.0022 | +0.0058 | +0.0074 |
| mcr · 0044 | unseen-continued-local | 1 | bce | 48000 | production | PHerc0841 | 0.2580 | -0.5928 | 0.5005 | 0.4937 | — | -0.0002 | — |
| mcr · 0044 | unseen-continued-local | 1 | bce | 48000 | production | PHerc1447 | 0.2839 | -0.3904 | 0.5004 | 0.4910 | — | -0.0022 | — |
| mcr · 0045 | unseen-continued-local | 1 | boundary | 48000 | production | PHerc0841 | 0.2629 | -0.5879 | 0.4999 | 0.4823 | -0.0113 | -0.0009 | +0.0049 |
| mcr · 0045 | unseen-continued-local | 1 | boundary | 48000 | production | PHerc1447 | 0.2836 | -0.3906 | 0.5012 | 0.4924 | +0.0014 | -0.0022 | -0.0003 |
| mcr · 0046 | unseen-continued-local | 2 | bce | 48000 | production | PHerc0841 | 0.3590 | -0.4918 | 0.5067 | 0.5431 | — | +0.0086 | — |
| mcr · 0046 | unseen-continued-local | 2 | bce | 48000 | production | PHerc1447 | 0.2811 | -0.3931 | 0.5010 | 0.4900 | — | +0.0003 | — |
| mcr · 0047 | unseen-continued-local | 2 | boundary | 48000 | production | PHerc0841 | 0.3391 | -0.5117 | 0.5025 | 0.5044 | -0.0386 | +0.0058 | -0.0200 |
| mcr · 0047 | unseen-continued-local | 2 | boundary | 48000 | production | PHerc1447 | 0.2818 | -0.3924 | 0.5004 | 0.4906 | +0.0006 | -0.0012 | +0.0007 |
| mcr · 0048 | seen-local-pair-ranking | 0 | bce | 48000 | production | PHerc0841 | 0.2949 | -0.5559 | 0.5081 | 0.5040 | — | +0.0125 | — |
| mcr · 0048 | seen-local-pair-ranking | 0 | bce | 48000 | production | PHerc1447 | 0.3172 | -0.3570 | 0.5017 | 0.4967 | — | +0.0012 | — |
| mcr · 0049 | seen-local-pair-ranking | 0 | paired | 48000 | production | PHerc0841 | 0.2767 | -0.5741 | 0.5027 | 0.5098 | +0.0058 | +0.0085 | -0.0182 |
| mcr · 0049 | seen-local-pair-ranking | 0 | paired | 48000 | production | PHerc1447 | 0.3538 | -0.3205 | 0.5006 | 0.4975 | +0.0008 | +0.0024 | +0.0365 |
| mcr · 0050 | seen-local-pair-ranking | 1 | bce | 48000 | production | PHerc0841 | 0.2300 | -0.6208 | 0.4971 | 0.5217 | — | -0.0003 | — |
| mcr · 0050 | seen-local-pair-ranking | 1 | bce | 48000 | production | PHerc1447 | 0.3111 | -0.3632 | 0.5010 | 0.4806 | — | +0.0041 | — |
| mcr · 0051 | seen-local-pair-ranking | 1 | paired | 48000 | production | PHerc0841 | 0.2393 | -0.6115 | 0.5029 | 0.4948 | -0.0269 | +0.0016 | +0.0093 |
| mcr · 0051 | seen-local-pair-ranking | 1 | paired | 48000 | production | PHerc1447 | 0.3016 | -0.3727 | 0.5008 | 0.5043 | +0.0236 | +0.0004 | -0.0095 |
| mcr · 0052 | seen-local-pair-ranking | 2 | bce | 48000 | production | PHerc0841 | 0.3241 | -0.5267 | 0.5061 | 0.5158 | — | +0.0192 | — |
| mcr · 0052 | seen-local-pair-ranking | 2 | bce | 48000 | production | PHerc1447 | 0.2785 | -0.3957 | 0.4999 | 0.5019 | — | -0.0012 | — |
| mcr · 0053 | seen-local-pair-ranking | 2 | paired | 48000 | production | PHerc0841 | 0.3268 | -0.5240 | 0.5030 | 0.5110 | -0.0048 | +0.0099 | +0.0027 |
| mcr · 0053 | seen-local-pair-ranking | 2 | paired | 48000 | production | PHerc1447 | 0.2702 | -0.4040 | 0.4979 | 0.4730 | -0.0288 | -0.0027 | -0.0083 |
| mcr · 0054 | fresh_neither-local-40k-ssl | 3 | bce | 48000 | production | PHerc0841 | 0.2968 | -0.5539 | 0.5013 | 0.4987 | — | +0.0073 | — |
| mcr · 0054 | fresh_neither-local-40k-ssl | 3 | bce | 48000 | production | PHerc1447 | 0.2673 | -0.4069 | 0.4994 | 0.4948 | — | -0.0013 | — |
| mcr · 0055 | fresh_neither-local-40k-ssl | 3 | boundary | 48000 | production | PHerc0841 | 0.3127 | -0.5381 | 0.5027 | 0.5012 | +0.0025 | +0.0058 | +0.0159 |
| mcr · 0055 | fresh_neither-local-40k-ssl | 3 | boundary | 48000 | production | PHerc1447 | 0.2751 | -0.3992 | 0.4995 | 0.4950 | +0.0002 | -0.0021 | +0.0078 |
| mcr · 0056 | fresh_neither-local-40k-ssl | 4 | bce | 48000 | production | PHerc0841 | 0.2464 | -0.6044 | 0.4988 | 0.4775 | — | -0.0028 | — |
| mcr · 0056 | fresh_neither-local-40k-ssl | 4 | bce | 48000 | production | PHerc1447 | 0.2796 | -0.3946 | 0.4974 | 0.4815 | — | -0.0003 | — |
| mcr · 0057 | fresh_neither-local-40k-ssl | 4 | boundary | 48000 | production | PHerc0841 | 0.2421 | -0.6087 | 0.4950 | 0.4835 | +0.0060 | -0.0044 | -0.0043 |
| mcr · 0057 | fresh_neither-local-40k-ssl | 4 | boundary | 48000 | production | PHerc1447 | 0.2814 | -0.3929 | 0.4961 | 0.4813 | -0.0001 | -0.0003 | +0.0017 |
| mcr · 0058 | fresh_neither-local-40k-ssl | 5 | bce | 48000 | production | PHerc0841 | 0.2392 | -0.6116 | 0.4987 | 0.5015 | — | -0.0015 | — |
| mcr · 0058 | fresh_neither-local-40k-ssl | 5 | bce | 48000 | production | PHerc1447 | 0.3045 | -0.3698 | 0.5009 | 0.4867 | — | -0.0019 | — |
| mcr · 0059 | fresh_neither-local-40k-ssl | 5 | boundary | 48000 | production | PHerc0841 | 0.2421 | -0.6087 | 0.5010 | 0.5029 | +0.0013 | +0.0009 | +0.0029 |
| mcr · 0059 | fresh_neither-local-40k-ssl | 5 | boundary | 48000 | production | PHerc1447 | 0.3046 | -0.3696 | 0.4997 | 0.4867 | +0.0000 | -0.0020 | +0.0002 |
| mcr · 0060 | seen-continued-multiresolution | 0 | bce | 48000 | production | PHerc0841 | 0.2577 | -0.5931 | 0.5028 | 0.4839 | — | -0.0011 | — |
| mcr · 0060 | seen-continued-multiresolution | 0 | bce | 48000 | production | PHerc1447 | 0.2751 | -0.3991 | 0.5005 | 0.4857 | — | -0.0029 | — |
| mcr · 0061 | seen-continued-multiresolution | 0 | boundary | 48000 | production | PHerc0841 | 0.2591 | -0.5917 | 0.5024 | 0.4890 | +0.0052 | -0.0009 | +0.0014 |
| mcr · 0061 | seen-continued-multiresolution | 0 | boundary | 48000 | production | PHerc1447 | 0.2778 | -0.3965 | 0.5004 | 0.4826 | -0.0030 | -0.0028 | +0.0026 |
| mcr · 0062 | seen-continued-multiresolution | 1 | bce | 48000 | production | PHerc0841 | 0.2280 | -0.6228 | 0.4960 | 0.4825 | — | -0.0053 | — |
| mcr · 0062 | seen-continued-multiresolution | 1 | bce | 48000 | production | PHerc1447 | 0.3203 | -0.3539 | 0.5039 | 0.5077 | — | +0.0040 | — |
| mcr · 0063 | seen-continued-multiresolution | 1 | boundary | 48000 | production | PHerc0841 | 0.2311 | -0.6197 | 0.4948 | 0.4733 | -0.0092 | -0.0048 | +0.0031 |
| mcr · 0063 | seen-continued-multiresolution | 1 | boundary | 48000 | production | PHerc1447 | 0.3183 | -0.3559 | 0.5043 | 0.5102 | +0.0025 | +0.0043 | -0.0020 |
| mcr · 0064 | seen-continued-multiresolution | 2 | bce | 48000 | production | PHerc0841 | 0.2748 | -0.5760 | 0.5014 | 0.5256 | — | +0.0052 | — |
| mcr · 0064 | seen-continued-multiresolution | 2 | bce | 48000 | production | PHerc1447 | 0.2839 | -0.3903 | 0.5001 | 0.4919 | — | -0.0026 | — |
| mcr · 0065 | seen-continued-multiresolution | 2 | boundary | 48000 | production | PHerc0841 | 0.2800 | -0.5708 | 0.5003 | 0.5179 | -0.0077 | +0.0042 | +0.0052 |
| mcr · 0065 | seen-continued-multiresolution | 2 | boundary | 48000 | production | PHerc1447 | 0.2853 | -0.3889 | 0.5003 | 0.4942 | +0.0023 | -0.0023 | +0.0014 |
| mcr · 0066 | unseen-local-pair-ranking | 0 | bce | 48000 | production | PHerc0841 | 0.2733 | -0.5775 | 0.5052 | 0.5065 | — | +0.0076 | — |
| mcr · 0066 | unseen-local-pair-ranking | 0 | bce | 48000 | production | PHerc1447 | 0.3034 | -0.3709 | 0.5023 | 0.5081 | — | +0.0054 | — |
| mcr · 0067 | unseen-local-pair-ranking | 0 | paired | 48000 | production | PHerc0841 | 0.2722 | -0.5786 | 0.5064 | 0.5158 | +0.0092 | +0.0066 | -0.0011 |
| mcr · 0067 | unseen-local-pair-ranking | 0 | paired | 48000 | production | PHerc1447 | 0.2906 | -0.3836 | 0.4973 | 0.4849 | -0.0231 | -0.0010 | -0.0128 |
| mcr · 0068 | unseen-local-pair-ranking | 1 | bce | 48000 | production | PHerc0841 | 0.2479 | -0.6029 | 0.5060 | 0.5196 | — | +0.0021 | — |
| mcr · 0068 | unseen-local-pair-ranking | 1 | bce | 48000 | production | PHerc1447 | 0.2720 | -0.4023 | 0.4993 | 0.5075 | — | -0.0057 | — |
| mcr · 0069 | unseen-local-pair-ranking | 1 | paired | 48000 | production | PHerc0841 | 0.2611 | -0.5897 | 0.4968 | 0.4815 | -0.0381 | +0.0046 | +0.0132 |
| mcr · 0069 | unseen-local-pair-ranking | 1 | paired | 48000 | production | PHerc1447 | 0.2799 | -0.3944 | 0.4998 | 0.4999 | -0.0076 | -0.0004 | +0.0079 |
| mcr · 0070 | unseen-local-pair-ranking | 2 | bce | 48000 | production | PHerc0841 | 0.2498 | -0.6010 | 0.4987 | 0.5015 | — | +0.0046 | — |
| mcr · 0070 | unseen-local-pair-ranking | 2 | bce | 48000 | production | PHerc1447 | 0.2689 | -0.4053 | 0.4999 | 0.4979 | — | -0.0026 | — |
| mcr · 0071 | unseen-local-pair-ranking | 2 | paired | 48000 | production | PHerc0841 | 0.2298 | -0.6210 | 0.5042 | 0.5115 | +0.0100 | +0.0023 | -0.0201 |
| mcr · 0071 | unseen-local-pair-ranking | 2 | paired | 48000 | production | PHerc1447 | 0.2535 | -0.4207 | 0.4996 | 0.4880 | -0.0099 | -0.0021 | -0.0154 |
| mcr · 0072 | seen-local-long | 0 | boundary | 48000 | production | PHerc0841 | 0.3112 | -0.5396 | 0.5044 | 0.5156 | — | +0.0110 | — |
| mcr · 0072 | seen-local-long | 0 | boundary | 48000 | production | PHerc1447 | 0.3297 | -0.3445 | 0.5023 | 0.4987 | — | +0.0040 | — |
| mcr · 0073 | seen-local-long | 1 | boundary | 48000 | production | PHerc0841 | 0.2529 | -0.5979 | 0.5084 | 0.5344 | — | +0.0027 | — |
| mcr · 0073 | seen-local-long | 1 | boundary | 48000 | production | PHerc1447 | 0.3098 | -0.3645 | 0.5004 | 0.4774 | — | +0.0030 | — |
| mcr · 0074 | seen-local-long | 2 | boundary | 48000 | production | PHerc0841 | 0.2747 | -0.5761 | 0.5016 | 0.5173 | — | +0.0089 | — |
| mcr · 0074 | seen-local-long | 2 | boundary | 48000 | production | PHerc1447 | 0.2698 | -0.4045 | 0.4999 | 0.4840 | — | +0.0009 | — |
| mcr · 0075 | unseen-local-long | 0 | boundary | 48000 | production | PHerc0841 | 0.2707 | -0.5800 | 0.5036 | 0.4929 | — | +0.0052 | — |
| mcr · 0075 | unseen-local-long | 0 | boundary | 48000 | production | PHerc1447 | 0.2997 | -0.3746 | 0.5025 | 0.5037 | — | +0.0033 | — |
| mcr · 0076 | unseen-local-long | 1 | boundary | 48000 | production | PHerc0841 | 0.2530 | -0.5977 | 0.5042 | 0.4994 | — | +0.0043 | — |
| mcr · 0076 | unseen-local-long | 1 | boundary | 48000 | production | PHerc1447 | 0.2827 | -0.3915 | 0.5003 | 0.5009 | — | -0.0013 | — |
| mcr · 0077 | unseen-local-long | 2 | boundary | 48000 | production | PHerc0841 | 0.2306 | -0.6202 | 0.5049 | 0.5367 | — | +0.0039 | — |
| mcr · 0077 | unseen-local-long | 2 | boundary | 48000 | production | PHerc1447 | 0.2637 | -0.4105 | 0.4995 | 0.4795 | — | -0.0027 | — |
| mcr · 0078 | seen-point-last2 | 0 | bce | 48000 | production | PHerc0841 | 0.2641 | -0.5867 | 0.4975 | 0.4990 | — | +0.0001 | — |
| mcr · 0078 | seen-point-last2 | 0 | bce | 48000 | production | PHerc1447 | 0.3282 | -0.3460 | 0.5027 | 0.5025 | — | +0.0025 | — |
| mcr · 0079 | seen-point-last2 | 0 | boundary | 48000 | production | PHerc0841 | 0.2641 | -0.5867 | 0.5011 | 0.5090 | +0.0100 | -0.0007 | -0.0000 |
| mcr · 0079 | seen-point-last2 | 0 | boundary | 48000 | production | PHerc1447 | 0.3199 | -0.3543 | 0.5028 | 0.4981 | -0.0045 | +0.0017 | -0.0083 |
| mcr · 0080 | seen-point-last2 | 1 | bce | 48000 | production | PHerc0841 | 0.2590 | -0.5918 | 0.4982 | 0.4908 | — | -0.0011 | — |
| mcr · 0080 | seen-point-last2 | 1 | bce | 48000 | production | PHerc1447 | 0.2840 | -0.3902 | 0.5000 | 0.5037 | — | +0.0012 | — |
| mcr · 0081 | seen-point-last2 | 1 | boundary | 48000 | production | PHerc0841 | 0.2611 | -0.5897 | 0.4983 | 0.4925 | +0.0017 | -0.0012 | +0.0021 |
| mcr · 0081 | seen-point-last2 | 1 | boundary | 48000 | production | PHerc1447 | 0.2846 | -0.3896 | 0.5001 | 0.5022 | -0.0016 | +0.0012 | +0.0006 |
| mcr · 0082 | seen-point-last2 | 2 | bce | 48000 | production | PHerc0841 | 0.2343 | -0.6165 | 0.5019 | 0.4927 | — | +0.0007 | — |
| mcr · 0082 | seen-point-last2 | 2 | bce | 48000 | production | PHerc1447 | 0.2917 | -0.3826 | 0.4984 | 0.4959 | — | -0.0004 | — |
| mcr · 0083 | seen-point-last2 | 2 | boundary | 48000 | production | PHerc0841 | 0.2692 | -0.5816 | 0.5023 | 0.4948 | +0.0021 | +0.0039 | +0.0349 |
| mcr · 0083 | seen-point-last2 | 2 | boundary | 48000 | production | PHerc1447 | 0.2727 | -0.4016 | 0.4980 | 0.4941 | -0.0018 | +0.0000 | -0.0190 |
| mcr · 0084 | unseen-point-last2 | 0 | bce | 48000 | production | PHerc0841 | 0.3191 | -0.5317 | 0.4996 | 0.5233 | — | +0.0002 | — |
| mcr · 0084 | unseen-point-last2 | 0 | bce | 48000 | production | PHerc1447 | 0.2733 | -0.4009 | 0.4981 | 0.4764 | — | +0.0015 | — |
| mcr · 0085 | unseen-point-last2 | 0 | boundary | 48000 | production | PHerc0841 | 0.3165 | -0.5343 | 0.5009 | 0.5035 | -0.0198 | +0.0025 | -0.0026 |
| mcr · 0085 | unseen-point-last2 | 0 | boundary | 48000 | production | PHerc1447 | 0.3159 | -0.3584 | 0.5006 | 0.4963 | +0.0198 | +0.0036 | +0.0425 |
| mcr · 0086 | unseen-point-last2 | 1 | bce | 48000 | production | PHerc0841 | 0.2811 | -0.5697 | 0.4986 | 0.4787 | — | +0.0026 | — |
| mcr · 0086 | unseen-point-last2 | 1 | bce | 48000 | production | PHerc1447 | 0.2895 | -0.3848 | 0.4999 | 0.4952 | — | +0.0003 | — |
| mcr · 0087 | unseen-point-last2 | 1 | boundary | 48000 | production | PHerc0841 | 0.2788 | -0.5720 | 0.4982 | 0.4789 | +0.0002 | +0.0022 | -0.0023 |
| mcr · 0087 | unseen-point-last2 | 1 | boundary | 48000 | production | PHerc1447 | 0.2858 | -0.3885 | 0.4997 | 0.5043 | +0.0092 | -0.0002 | -0.0037 |
| mcr · 0088 | unseen-point-last2 | 2 | bce | 48000 | production | PHerc0841 | 0.2158 | -0.6350 | 0.4997 | 0.5146 | — | +0.0003 | — |
| mcr · 0088 | unseen-point-last2 | 2 | bce | 48000 | production | PHerc1447 | 0.2747 | -0.3995 | 0.4982 | 0.4996 | — | +0.0021 | — |
| mcr · 0089 | unseen-point-last2 | 2 | boundary | 48000 | production | PHerc0841 | 0.2109 | -0.6399 | 0.5004 | 0.5115 | -0.0031 | -0.0002 | -0.0049 |
| mcr · 0089 | unseen-point-last2 | 2 | boundary | 48000 | production | PHerc1447 | 0.2685 | -0.4057 | 0.4982 | 0.4946 | -0.0050 | +0.0008 | -0.0062 |
| mcr · 0090 | seen-local-frozen | 0 | bce | 48000 | production | PHerc0841 | 0.2984 | -0.5524 | 0.5021 | 0.5371 | — | +0.0124 | — |
| mcr · 0090 | seen-local-frozen | 0 | bce | 48000 | production | PHerc1447 | 0.2843 | -0.3900 | 0.5030 | 0.5025 | — | +0.0002 | — |
| mcr · 0091 | seen-local-frozen | 0 | boundary | 48000 | production | PHerc0841 | 0.3010 | -0.5498 | 0.5024 | 0.5067 | -0.0304 | +0.0072 | +0.0026 |
| mcr · 0091 | seen-local-frozen | 0 | boundary | 48000 | production | PHerc1447 | 0.2905 | -0.3837 | 0.5051 | 0.5054 | +0.0030 | +0.0036 | +0.0062 |
| mcr · 0092 | seen-local-frozen | 1 | bce | 48000 | production | PHerc0841 | 0.3042 | -0.5466 | 0.5075 | 0.5069 | — | +0.0069 | — |
| mcr · 0092 | seen-local-frozen | 1 | bce | 48000 | production | PHerc1447 | 0.2736 | -0.4006 | 0.5030 | 0.4954 | — | -0.0004 | — |
| mcr · 0093 | seen-local-frozen | 1 | boundary | 48000 | production | PHerc0841 | 0.2997 | -0.5511 | 0.5030 | 0.4873 | -0.0196 | +0.0113 | -0.0045 |
| mcr · 0093 | seen-local-frozen | 1 | boundary | 48000 | production | PHerc1447 | 0.2811 | -0.3931 | 0.5022 | 0.5027 | +0.0074 | +0.0019 | +0.0075 |
| mcr · 0094 | seen-local-frozen | 2 | bce | 48000 | production | PHerc0841 | 0.2959 | -0.5549 | 0.5078 | 0.4906 | — | +0.0081 | — |
| mcr · 0094 | seen-local-frozen | 2 | bce | 48000 | production | PHerc1447 | 0.2701 | -0.4041 | 0.5035 | 0.4945 | — | -0.0017 | — |
| mcr · 0095 | seen-local-frozen | 2 | boundary | 48000 | production | PHerc0841 | 0.3243 | -0.5265 | 0.4990 | 0.4764 | -0.0142 | +0.0097 | +0.0284 |
| mcr · 0095 | seen-local-frozen | 2 | boundary | 48000 | production | PHerc1447 | 0.2663 | -0.4079 | 0.5033 | 0.5114 | +0.0169 | -0.0010 | -0.0038 |
| mcr · 0096 | unseen-local-frozen | 0 | bce | 48000 | production | PHerc0841 | 0.2908 | -0.5600 | 0.5052 | 0.5208 | — | +0.0097 | — |
| mcr · 0096 | unseen-local-frozen | 0 | bce | 48000 | production | PHerc1447 | 0.2654 | -0.4088 | 0.5010 | 0.4926 | — | -0.0042 | — |
| mcr · 0097 | unseen-local-frozen | 0 | boundary | 48000 | production | PHerc0841 | 0.3080 | -0.5428 | 0.5138 | 0.5260 | +0.0052 | +0.0165 | +0.0172 |
| mcr · 0097 | unseen-local-frozen | 0 | boundary | 48000 | production | PHerc1447 | 0.2698 | -0.4044 | 0.5024 | 0.4960 | +0.0034 | -0.0035 | +0.0044 |
| mcr · 0098 | unseen-local-frozen | 1 | bce | 48000 | production | PHerc0841 | 0.2595 | -0.5913 | 0.5013 | 0.5110 | — | +0.0028 | — |
| mcr · 0098 | unseen-local-frozen | 1 | bce | 48000 | production | PHerc1447 | 0.2846 | -0.3897 | 0.5019 | 0.5066 | — | -0.0000 | — |
| mcr · 0099 | unseen-local-frozen | 1 | boundary | 48000 | production | PHerc0841 | 0.2615 | -0.5893 | 0.5060 | 0.5100 | -0.0010 | +0.0041 | +0.0020 |
| mcr · 0099 | unseen-local-frozen | 1 | boundary | 48000 | production | PHerc1447 | 0.2759 | -0.3984 | 0.5032 | 0.5129 | +0.0063 | -0.0002 | -0.0087 |
| mcr · 0100 | unseen-local-frozen | 2 | bce | 48000 | production | PHerc0841 | 0.2738 | -0.5770 | 0.5049 | 0.4998 | — | +0.0073 | — |
| mcr · 0100 | unseen-local-frozen | 2 | bce | 48000 | production | PHerc1447 | 0.2537 | -0.4205 | 0.4991 | 0.4968 | — | -0.0048 | — |
| mcr · 0101 | unseen-local-frozen | 2 | boundary | 48000 | production | PHerc0841 | 0.2555 | -0.5953 | 0.5040 | 0.5117 | +0.0119 | +0.0087 | -0.0183 |
| mcr · 0101 | unseen-local-frozen | 2 | boundary | 48000 | production | PHerc1447 | 0.2612 | -0.4131 | 0.4986 | 0.4975 | +0.0006 | -0.0020 | +0.0074 |
| mcr · 0102 | seen-local-wide-band | 0 | boundary | 48000 | production | PHerc0841 | 0.2610 | -0.5898 | 0.5048 | 0.5121 | — | +0.0061 | — |
| mcr · 0102 | seen-local-wide-band | 0 | boundary | 48000 | production | PHerc1447 | 0.3171 | -0.3571 | 0.5019 | 0.5011 | — | +0.0013 | — |
| mcr · 0103 | seen-local-wide-band | 1 | boundary | 48000 | production | PHerc0841 | 0.2418 | -0.6090 | 0.4970 | 0.4923 | — | +0.0009 | — |
| mcr · 0103 | seen-local-wide-band | 1 | boundary | 48000 | production | PHerc1447 | 0.3098 | -0.3645 | 0.5001 | 0.5156 | — | +0.0020 | — |
| mcr · 0104 | seen-local-wide-band | 2 | boundary | 48000 | production | PHerc0841 | 0.2996 | -0.5512 | 0.5036 | 0.5046 | — | +0.0147 | — |
| mcr · 0104 | seen-local-wide-band | 2 | boundary | 48000 | production | PHerc1447 | 0.2663 | -0.4080 | 0.4987 | 0.4875 | — | -0.0020 | — |
| mcr · 0105 | unseen-local-wide-band | 0 | boundary | 48000 | production | PHerc0841 | 0.2840 | -0.5668 | 0.5040 | 0.4744 | — | +0.0100 | — |
| mcr · 0105 | unseen-local-wide-band | 0 | boundary | 48000 | production | PHerc1447 | 0.2991 | -0.3752 | 0.4998 | 0.4965 | — | +0.0028 | — |
| mcr · 0106 | unseen-local-wide-band | 1 | boundary | 48000 | production | PHerc0841 | 0.2447 | -0.6061 | 0.5002 | 0.4917 | — | +0.0030 | — |
| mcr · 0106 | unseen-local-wide-band | 1 | boundary | 48000 | production | PHerc1447 | 0.2761 | -0.3981 | 0.5007 | 0.5001 | — | -0.0008 | — |
| mcr · 0107 | unseen-local-wide-band | 2 | boundary | 48000 | production | PHerc0841 | 0.2164 | -0.6344 | 0.5017 | 0.5158 | — | -0.0023 | — |
| mcr · 0107 | unseen-local-wide-band | 2 | boundary | 48000 | production | PHerc1447 | 0.2560 | -0.4182 | 0.4974 | 0.4694 | — | -0.0058 | — |
| mcr · 0108 | seen-local-last4 | 0 | bce | 48000 | production | PHerc0841 | 0.3482 | -0.5026 | 0.5004 | 0.5046 | — | +0.0124 | — |
| mcr · 0108 | seen-local-last4 | 0 | bce | 48000 | production | PHerc1447 | 0.2708 | -0.4035 | 0.4991 | 0.4955 | — | +0.0011 | — |
| mcr · 0109 | seen-local-last4 | 0 | boundary | 48000 | production | PHerc0841 | 0.3158 | -0.5350 | 0.5012 | 0.5046 | +0.0000 | +0.0072 | -0.0324 |
| mcr · 0109 | seen-local-last4 | 0 | boundary | 48000 | production | PHerc1447 | 0.2734 | -0.4008 | 0.4988 | 0.4891 | -0.0063 | +0.0012 | +0.0027 |
| mcr · 0110 | seen-local-last4 | 1 | bce | 48000 | production | PHerc0841 | 0.2717 | -0.5791 | 0.5008 | 0.4965 | — | +0.0086 | — |
| mcr · 0110 | seen-local-last4 | 1 | bce | 48000 | production | PHerc1447 | 0.2985 | -0.3757 | 0.4993 | 0.5019 | — | -0.0011 | — |
| mcr · 0111 | seen-local-last4 | 1 | boundary | 48000 | production | PHerc0841 | 0.2568 | -0.5940 | 0.5010 | 0.4977 | +0.0012 | +0.0043 | -0.0150 |
| mcr · 0111 | seen-local-last4 | 1 | boundary | 48000 | production | PHerc1447 | 0.3016 | -0.3726 | 0.5020 | 0.4756 | -0.0263 | -0.0005 | +0.0031 |
| mcr · 0112 | seen-local-last4 | 2 | bce | 48000 | production | PHerc0841 | 0.2950 | -0.5558 | 0.5021 | 0.5000 | — | +0.0109 | — |
| mcr · 0112 | seen-local-last4 | 2 | bce | 48000 | production | PHerc1447 | 0.2584 | -0.4158 | 0.5018 | 0.5008 | — | -0.0008 | — |

## Native Paris 4

Within-window scores are computed from sealed zero-depth logits on the locked marks. The pooled native target contains seven mixed windows. Pair scores from the same window are spatially dependent. The constant and crop-mean controls in the reference table give 0.5000 on both local metrics.

| Queue · job | Settings | Seed | Objective | Set | Winding | AP | Δ AP vs archived PS8 | Δ AP vs BCE | Shifted AP | AP minus shifted [95%] | Within-mixed AUROC (windows) | Adjacent pair win (pairs) | Shifted pair win |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| dgx · 0000 | layers=0, views=4, updates=3200 | 0 | bce | production | Paris4_w00 | 0.4396 | +0.0566 | — | 0.3142 | +0.1254 [-0.0618, +0.3044] | 0.5896 (4) | 0.5714 (42) | 0.5595 |
| dgx · 0000 | layers=0, views=4, updates=3200 | 0 | bce | production | Paris4_w01 | 0.1733 | -0.0148 | — | 0.2351 | -0.0619 [-0.1404, -0.0119] | 0.6804 (3) | 0.5319 (47) | 0.5053 |
| dgx · 0000 | layers=0, views=4, updates=3200 | 0 | bce | production | pooled | 0.2969 | +0.0262 | — | 0.2715 | +0.0254 [-0.0658, +0.1569] | 0.6285 (7) | 0.5506 (89) | 0.5309 |
| dgx · 0001 | layers=1, views=4, updates=3200 | 0 | bce | production | Paris4_w00 | 0.3847 | +0.0017 | — | 0.3010 | +0.0837 [-0.0753, +0.2490] | 0.5548 (4) | 0.5833 (42) | 0.5119 |
| dgx · 0001 | layers=1, views=4, updates=3200 | 0 | bce | production | Paris4_w01 | 0.2612 | +0.0731 | — | 0.2718 | -0.0107 [-0.2088, +0.2805] | 0.6746 (3) | 0.6064 (47) | 0.6809 |
| dgx · 0001 | layers=1, views=4, updates=3200 | 0 | bce | production | pooled | 0.3112 | +0.0404 | — | 0.2717 | +0.0395 [-0.0737, +0.2015] | 0.6061 (7) | 0.5955 (89) | 0.6011 |
| dgx · 0002 | layers=1, views=4, updates=3200 | 0 | boundary | production | Paris4_w00 | 0.3738 | -0.0092 | -0.0109 | 0.2877 | +0.0861 [-0.0691, +0.2369] | 0.5839 (4) | 0.6667 (42) | 0.5952 |
| dgx · 0002 | layers=1, views=4, updates=3200 | 0 | boundary | production | Paris4_w01 | 0.2313 | +0.0432 | -0.0298 | 0.2707 | -0.0394 [-0.2527, +0.2123] | 0.7139 (3) | 0.6489 (47) | 0.6277 |
| dgx · 0002 | layers=1, views=4, updates=3200 | 0 | boundary | production | pooled | 0.2843 | +0.0136 | -0.0268 | 0.2607 | +0.0236 [-0.0871, +0.1623] | 0.6396 (7) | 0.6573 (89) | 0.6124 |
| dgx · 0003 | layers=0, views=4, updates=3200 | 0 | boundary | production | Paris4_w00 | 0.4183 | +0.0353 | -0.0213 | 0.3105 | +0.1078 [-0.0629, +0.2899] | 0.6044 (4) | 0.4762 (42) | 0.5595 |
| dgx · 0003 | layers=0, views=4, updates=3200 | 0 | boundary | production | Paris4_w01 | 0.1810 | -0.0071 | +0.0077 | 0.2388 | -0.0577 [-0.1459, +0.0195] | 0.6623 (3) | 0.5106 (47) | 0.5106 |
| dgx · 0003 | layers=0, views=4, updates=3200 | 0 | boundary | production | pooled | 0.2710 | +0.0002 | -0.0259 | 0.2678 | +0.0032 [-0.0718, +0.1233] | 0.6292 (7) | 0.4944 (89) | 0.5337 |
| dgx · 0004 | layers=2, views=4, updates=3200 | 0 | bce | production | Paris4_w00 | 0.3767 | -0.0063 | — | 0.2998 | +0.0769 [-0.0756, +0.2462] | 0.5204 (4) | 0.5714 (42) | 0.4881 |
| dgx · 0004 | layers=2, views=4, updates=3200 | 0 | bce | production | Paris4_w01 | 0.2582 | +0.0702 | — | 0.2123 | +0.0459 [-0.0577, +0.2613] | 0.5580 (3) | 0.5532 (47) | 0.6596 |
| dgx · 0004 | layers=2, views=4, updates=3200 | 0 | bce | production | pooled | 0.3133 | +0.0425 | — | 0.2582 | +0.0551 [-0.0396, +0.1962] | 0.5365 (7) | 0.5618 (89) | 0.5787 |
| dgx · 0005 | layers=2, views=4, updates=3200 | 0 | boundary | production | Paris4_w00 | 0.3728 | -0.0102 | -0.0039 | 0.3026 | +0.0702 [-0.0629, +0.2452] | 0.5370 (4) | 0.6548 (42) | 0.4940 |
| dgx · 0005 | layers=2, views=4, updates=3200 | 0 | boundary | production | Paris4_w01 | 0.2257 | +0.0376 | -0.0325 | 0.2135 | +0.0122 [-0.0963, +0.1282] | 0.5539 (3) | 0.5745 (47) | 0.6277 |
| dgx · 0005 | layers=2, views=4, updates=3200 | 0 | boundary | production | pooled | 0.2917 | +0.0209 | -0.0216 | 0.2591 | +0.0326 [-0.0481, +0.1480] | 0.5443 (7) | 0.6124 (89) | 0.5646 |
| dgx · 0006 | layers=4, views=4, updates=3200 | 0 | bce | production | Paris4_w00 | 0.4210 | +0.0380 | — | 0.3559 | +0.0650 [-0.1011, +0.2142] | 0.5003 (4) | 0.4643 (42) | 0.5298 |
| dgx · 0006 | layers=4, views=4, updates=3200 | 0 | bce | production | Paris4_w01 | 0.2115 | +0.0235 | — | 0.1855 | +0.0261 [-0.0166, +0.1162] | 0.4939 (3) | 0.5106 (47) | 0.6170 |
| dgx · 0006 | layers=4, views=4, updates=3200 | 0 | bce | production | pooled | 0.3093 | +0.0385 | — | 0.2805 | +0.0288 [-0.0599, +0.1272] | 0.4976 (7) | 0.4888 (89) | 0.5758 |
| dgx · 0007 | layers=4, views=4, updates=3200 | 0 | boundary | production | Paris4_w00 | 0.3755 | -0.0075 | -0.0455 | 0.3383 | +0.0371 [-0.0910, +0.1754] | 0.5764 (4) | 0.6667 (42) | 0.5298 |
| dgx · 0007 | layers=4, views=4, updates=3200 | 0 | boundary | production | Paris4_w01 | 0.1962 | +0.0081 | -0.0153 | 0.1808 | +0.0154 [-0.0232, +0.0859] | 0.4543 (3) | 0.5213 (47) | 0.5745 |
| dgx · 0007 | layers=4, views=4, updates=3200 | 0 | boundary | production | pooled | 0.2826 | +0.0118 | -0.0267 | 0.2684 | +0.0142 [-0.0556, +0.0963] | 0.5241 (7) | 0.5899 (89) | 0.5534 |
| dgx · 0008 | layers=8, views=4, updates=3200 | 0 | bce | production | Paris4_w00 | 0.3744 | -0.0085 | — | 0.3511 | +0.0234 [-0.1174, +0.1521] | 0.5709 (4) | 0.6667 (42) | 0.5893 |
| dgx · 0008 | layers=8, views=4, updates=3200 | 0 | bce | production | Paris4_w01 | 0.2284 | +0.0403 | — | 0.2214 | +0.0070 [-0.1258, +0.1353] | 0.4996 (3) | 0.4255 (47) | 0.6702 |
| dgx · 0008 | layers=8, views=4, updates=3200 | 0 | bce | production | pooled | 0.3148 | +0.0440 | — | 0.2869 | +0.0280 [-0.0733, +0.1449] | 0.5403 (7) | 0.5393 (89) | 0.6320 |
| dgx · 0009 | layers=8, views=4, updates=3200 | 0 | boundary | production | Paris4_w00 | 0.3776 | -0.0054 | +0.0032 | 0.3670 | +0.0106 [-0.1280, +0.1495] | 0.6626 (4) | 0.7381 (42) | 0.5833 |
| dgx · 0009 | layers=8, views=4, updates=3200 | 0 | boundary | production | Paris4_w01 | 0.1946 | +0.0066 | -0.0338 | 0.1948 | -0.0001 [-0.0929, +0.0914] | 0.4795 (3) | 0.4574 (47) | 0.6223 |
| dgx · 0009 | layers=8, views=4, updates=3200 | 0 | boundary | production | pooled | 0.2979 | +0.0272 | -0.0169 | 0.2835 | +0.0145 [-0.0841, +0.1300] | 0.5841 (7) | 0.5899 (89) | 0.6039 |
| dgx · 0010 | layers=0, views=4, updates=3200 | 1 | bce | production | Paris4_w00 | 0.4373 | +0.0544 | — | 0.3134 | +0.1240 [-0.0645, +0.3018] | 0.5937 (4) | 0.5833 (42) | 0.5476 |
| dgx · 0010 | layers=0, views=4, updates=3200 | 1 | bce | production | Paris4_w01 | 0.1735 | -0.0146 | — | 0.2378 | -0.0644 [-0.1446, -0.0150] | 0.6716 (3) | 0.5426 (47) | 0.5106 |
| dgx · 0010 | layers=0, views=4, updates=3200 | 1 | bce | production | pooled | 0.2954 | +0.0247 | — | 0.2725 | +0.0229 [-0.0684, +0.1527] | 0.6271 (7) | 0.5618 (89) | 0.5281 |
| dgx · 0011 | layers=1, views=4, updates=3200 | 1 | bce | production | Paris4_w00 | 0.3442 | -0.0387 | — | 0.2993 | +0.0449 [-0.0830, +0.2201] | 0.4815 (4) | 0.4881 (42) | 0.5595 |
| dgx · 0011 | layers=1, views=4, updates=3200 | 1 | bce | production | Paris4_w01 | 0.2901 | +0.1020 | — | 0.3261 | -0.0360 [-0.2324, +0.2763] | 0.6177 (3) | 0.5745 (47) | 0.6702 |
| dgx · 0011 | layers=1, views=4, updates=3200 | 1 | bce | production | pooled | 0.3166 | +0.0458 | — | 0.2813 | +0.0353 [-0.0785, +0.1814] | 0.5399 (7) | 0.5337 (89) | 0.6180 |
| dgx · 0012 | layers=1, views=4, updates=3200 | 1 | boundary | production | Paris4_w00 | 0.3516 | -0.0314 | +0.0074 | 0.3007 | +0.0509 [-0.0854, +0.2218] | 0.5006 (4) | 0.5595 (42) | 0.5774 |
| dgx · 0012 | layers=1, views=4, updates=3200 | 1 | boundary | production | Paris4_w01 | 0.2577 | +0.0696 | -0.0324 | 0.3196 | -0.0619 [-0.2737, +0.2440] | 0.6471 (3) | 0.6170 (47) | 0.6702 |
| dgx · 0012 | layers=1, views=4, updates=3200 | 1 | boundary | production | pooled | 0.3012 | +0.0304 | -0.0154 | 0.2778 | +0.0234 [-0.0933, +0.1638] | 0.5634 (7) | 0.5899 (89) | 0.6264 |
| dgx · 0013 | layers=0, views=4, updates=3200 | 1 | boundary | production | Paris4_w00 | 0.4207 | +0.0377 | -0.0167 | 0.3084 | +0.1123 [-0.0600, +0.2855] | 0.6065 (4) | 0.4762 (42) | 0.5476 |
| dgx · 0013 | layers=0, views=4, updates=3200 | 1 | boundary | production | Paris4_w01 | 0.1804 | -0.0077 | +0.0069 | 0.2413 | -0.0610 [-0.1485, +0.0166] | 0.6429 (3) | 0.4681 (47) | 0.5213 |
| dgx · 0013 | layers=0, views=4, updates=3200 | 1 | boundary | production | pooled | 0.2713 | +0.0006 | -0.0241 | 0.2679 | +0.0035 [-0.0740, +0.1256] | 0.6221 (7) | 0.4719 (89) | 0.5337 |
| dgx · 0014 | layers=2, views=4, updates=3200 | 1 | bce | production | Paris4_w00 | 0.3600 | -0.0230 | — | 0.3053 | +0.0547 [-0.0840, +0.2400] | 0.4013 (4) | 0.5119 (42) | 0.4643 |
| dgx · 0014 | layers=2, views=4, updates=3200 | 1 | bce | production | Paris4_w01 | 0.3336 | +0.1455 | — | 0.3178 | +0.0158 [-0.1930, +0.2903] | 0.5526 (3) | 0.5319 (47) | 0.6702 |
| dgx · 0014 | layers=2, views=4, updates=3200 | 1 | bce | production | pooled | 0.3388 | +0.0680 | — | 0.2883 | +0.0505 [-0.0592, +0.1983] | 0.4661 (7) | 0.5225 (89) | 0.5730 |
| dgx · 0015 | layers=2, views=4, updates=3200 | 1 | boundary | production | Paris4_w00 | 0.3729 | -0.0101 | +0.0129 | 0.3051 | +0.0678 [-0.0746, +0.2252] | 0.4346 (4) | 0.5952 (42) | 0.5179 |
| dgx · 0015 | layers=2, views=4, updates=3200 | 1 | boundary | production | Paris4_w01 | 0.2804 | +0.0923 | -0.0531 | 0.2976 | -0.0171 [-0.1908, +0.1915] | 0.5536 (3) | 0.5532 (47) | 0.6436 |
| dgx · 0015 | layers=2, views=4, updates=3200 | 1 | boundary | production | pooled | 0.3186 | +0.0478 | -0.0201 | 0.2845 | +0.0341 [-0.0605, +0.1570] | 0.4856 (7) | 0.5730 (89) | 0.5843 |
| dgx · 0016 | layers=4, views=4, updates=3200 | 1 | bce | production | Paris4_w00 | 0.3649 | -0.0181 | — | 0.3367 | +0.0282 [-0.0956, +0.1707] | 0.4401 (4) | 0.4762 (42) | 0.4881 |
| dgx · 0016 | layers=4, views=4, updates=3200 | 1 | bce | production | Paris4_w01 | 0.2597 | +0.0716 | — | 0.2329 | +0.0267 [-0.0585, +0.2239] | 0.4574 (3) | 0.4787 (47) | 0.6596 |
| dgx · 0016 | layers=4, views=4, updates=3200 | 1 | bce | production | pooled | 0.3137 | +0.0429 | — | 0.2839 | +0.0298 [-0.0568, +0.1426] | 0.4475 (7) | 0.4775 (89) | 0.5787 |
| dgx · 0017 | layers=4, views=4, updates=3200 | 1 | boundary | production | Paris4_w00 | 0.3314 | -0.0515 | -0.0335 | 0.3233 | +0.0081 [-0.0969, +0.1428] | 0.5307 (4) | 0.6905 (42) | 0.5536 |
| dgx · 0017 | layers=4, views=4, updates=3200 | 1 | boundary | production | Paris4_w01 | 0.2309 | +0.0428 | -0.0288 | 0.2091 | +0.0218 [-0.0547, +0.1990] | 0.4414 (3) | 0.5106 (47) | 0.5372 |
| dgx · 0017 | layers=4, views=4, updates=3200 | 1 | boundary | production | pooled | 0.2830 | +0.0122 | -0.0308 | 0.2731 | +0.0099 [-0.0648, +0.1075] | 0.4924 (7) | 0.5955 (89) | 0.5449 |
| dgx · 0018 | layers=8, views=4, updates=3200 | 1 | bce | production | Paris4_w00 | 0.3138 | -0.0692 | — | 0.3249 | -0.0111 [-0.1173, +0.1194] | 0.3819 (4) | 0.6071 (42) | 0.5774 |
| dgx · 0018 | layers=8, views=4, updates=3200 | 1 | bce | production | Paris4_w01 | 0.2883 | +0.1002 | — | 0.2600 | +0.0283 [-0.1385, +0.2184] | 0.4594 (3) | 0.4681 (47) | 0.6702 |
| dgx · 0018 | layers=8, views=4, updates=3200 | 1 | bce | production | pooled | 0.3004 | +0.0296 | — | 0.2892 | +0.0112 [-0.0814, +0.1141] | 0.4151 (7) | 0.5337 (89) | 0.6264 |
| dgx · 0019 | layers=8, views=4, updates=3200 | 1 | boundary | production | Paris4_w00 | 0.2953 | -0.0876 | -0.0185 | 0.3221 | -0.0268 [-0.1157, +0.0931] | 0.4644 (4) | 0.7143 (42) | 0.6012 |
| dgx · 0019 | layers=8, views=4, updates=3200 | 1 | boundary | production | Paris4_w01 | 0.2474 | +0.0593 | -0.0410 | 0.2273 | +0.0200 [-0.1166, +0.1872] | 0.4394 (3) | 0.4787 (47) | 0.5851 |
| dgx · 0019 | layers=8, views=4, updates=3200 | 1 | boundary | production | pooled | 0.2727 | +0.0019 | -0.0277 | 0.2790 | -0.0063 [-0.0874, +0.0930] | 0.4537 (7) | 0.5899 (89) | 0.5927 |
| dgx · 0020 | layers=0, views=4, updates=3200 | 2 | bce | production | Paris4_w00 | 0.4393 | +0.0563 | — | 0.3165 | +0.1228 [-0.0632, +0.2997] | 0.5765 (4) | 0.5952 (42) | 0.5655 |
| dgx · 0020 | layers=0, views=4, updates=3200 | 2 | bce | production | Paris4_w01 | 0.1790 | -0.0091 | — | 0.2384 | -0.0594 [-0.1398, -0.0098] | 0.7101 (3) | 0.5426 (47) | 0.5319 |
| dgx · 0020 | layers=0, views=4, updates=3200 | 2 | bce | production | pooled | 0.3062 | +0.0354 | — | 0.2734 | +0.0329 [-0.0659, +0.1598] | 0.6338 (7) | 0.5674 (89) | 0.5478 |
| dgx · 0021 | layers=1, views=4, updates=3200 | 2 | bce | production | Paris4_w00 | 0.3657 | -0.0173 | — | 0.3012 | +0.0645 [-0.0821, +0.2209] | 0.5091 (4) | 0.5952 (42) | 0.5357 |
| dgx · 0021 | layers=1, views=4, updates=3200 | 2 | bce | production | Paris4_w01 | 0.2880 | +0.0999 | — | 0.2631 | +0.0249 [-0.1981, +0.3436] | 0.6976 (3) | 0.5745 (47) | 0.6915 |
| dgx · 0021 | layers=1, views=4, updates=3200 | 2 | bce | production | pooled | 0.3231 | +0.0523 | — | 0.2669 | +0.0562 [-0.0664, +0.2147] | 0.5899 (7) | 0.5843 (89) | 0.6180 |
| dgx · 0022 | layers=1, views=4, updates=3200 | 2 | boundary | production | Paris4_w00 | 0.3601 | -0.0228 | -0.0055 | 0.2889 | +0.0713 [-0.0810, +0.2178] | 0.5351 (4) | 0.6667 (42) | 0.5833 |
| dgx · 0022 | layers=1, views=4, updates=3200 | 2 | boundary | production | Paris4_w01 | 0.2449 | +0.0568 | -0.0431 | 0.2753 | -0.0304 [-0.2661, +0.2496] | 0.7101 (3) | 0.6596 (47) | 0.6649 |
| dgx · 0022 | layers=1, views=4, updates=3200 | 2 | boundary | production | pooled | 0.2928 | +0.0220 | -0.0303 | 0.2620 | +0.0308 [-0.0878, +0.1629] | 0.6101 (7) | 0.6629 (89) | 0.6264 |
| dgx · 0023 | layers=0, views=4, updates=3200 | 2 | boundary | production | Paris4_w00 | 0.4234 | +0.0404 | -0.0159 | 0.3170 | +0.1064 [-0.0636, +0.2814] | 0.5859 (4) | 0.5119 (42) | 0.5595 |
| dgx · 0023 | layers=0, views=4, updates=3200 | 2 | boundary | production | Paris4_w01 | 0.1875 | -0.0006 | +0.0086 | 0.2425 | -0.0550 [-0.1463, +0.0261] | 0.7004 (3) | 0.5319 (47) | 0.5319 |
| dgx · 0023 | layers=0, views=4, updates=3200 | 2 | boundary | production | pooled | 0.2835 | +0.0127 | -0.0227 | 0.2725 | +0.0110 [-0.0698, +0.1345] | 0.6350 (7) | 0.5225 (89) | 0.5449 |
| dgx · 0024 | layers=2, views=4, updates=3200 | 2 | bce | production | Paris4_w00 | 0.3772 | -0.0058 | — | 0.3166 | +0.0606 [-0.0950, +0.2309] | 0.4741 (4) | 0.5714 (42) | 0.5000 |
| dgx · 0024 | layers=2, views=4, updates=3200 | 2 | bce | production | Paris4_w01 | 0.2762 | +0.0882 | — | 0.2106 | +0.0656 [-0.0634, +0.3191] | 0.6254 (3) | 0.5638 (47) | 0.6330 |
| dgx · 0024 | layers=2, views=4, updates=3200 | 2 | bce | production | pooled | 0.3250 | +0.0542 | — | 0.2650 | +0.0600 [-0.0463, +0.2068] | 0.5389 (7) | 0.5674 (89) | 0.5702 |
| dgx · 0025 | layers=2, views=4, updates=3200 | 2 | boundary | production | Paris4_w00 | 0.3722 | -0.0108 | -0.0050 | 0.3160 | +0.0562 [-0.0780, +0.1985] | 0.5020 (4) | 0.6786 (42) | 0.5179 |
| dgx · 0025 | layers=2, views=4, updates=3200 | 2 | boundary | production | Paris4_w01 | 0.2321 | +0.0440 | -0.0441 | 0.2026 | +0.0295 [-0.0958, +0.1853] | 0.6065 (3) | 0.5426 (47) | 0.6011 |
| dgx · 0025 | layers=2, views=4, updates=3200 | 2 | boundary | production | pooled | 0.2948 | +0.0240 | -0.0302 | 0.2624 | +0.0324 [-0.0534, +0.1480] | 0.5468 (7) | 0.6067 (89) | 0.5618 |
| dgx · 0026 | layers=4, views=4, updates=3200 | 2 | bce | production | Paris4_w00 | 0.4064 | +0.0235 | — | 0.3570 | +0.0495 [-0.0972, +0.1778] | 0.4116 (4) | 0.4167 (42) | 0.4940 |
| dgx · 0026 | layers=4, views=4, updates=3200 | 2 | bce | production | Paris4_w01 | 0.2498 | +0.0617 | — | 0.1934 | +0.0564 [-0.0086, +0.2175] | 0.4896 (3) | 0.5532 (47) | 0.6543 |
| dgx · 0026 | layers=4, views=4, updates=3200 | 2 | bce | production | pooled | 0.3261 | +0.0553 | — | 0.2831 | +0.0430 [-0.0406, +0.1409] | 0.4450 (7) | 0.4888 (89) | 0.5787 |
| dgx · 0027 | layers=4, views=4, updates=3200 | 2 | boundary | production | Paris4_w00 | 0.3603 | -0.0227 | -0.0461 | 0.3436 | +0.0167 [-0.0916, +0.1340] | 0.5036 (4) | 0.5238 (42) | 0.5119 |
| dgx · 0027 | layers=4, views=4, updates=3200 | 2 | boundary | production | Paris4_w01 | 0.2146 | +0.0265 | -0.0352 | 0.1832 | +0.0314 [-0.0202, +0.1557] | 0.4521 (3) | 0.5532 (47) | 0.5106 |
| dgx · 0027 | layers=4, views=4, updates=3200 | 2 | boundary | production | pooled | 0.2885 | +0.0177 | -0.0376 | 0.2711 | +0.0175 [-0.0472, +0.1072] | 0.4815 (7) | 0.5393 (89) | 0.5112 |
| dgx · 0028 | layers=8, views=4, updates=3200 | 2 | bce | production | Paris4_w00 | 0.3576 | -0.0254 | — | 0.3445 | +0.0131 [-0.1102, +0.1472] | 0.4510 (4) | 0.5595 (42) | 0.5536 |
| dgx · 0028 | layers=8, views=4, updates=3200 | 2 | bce | production | Paris4_w01 | 0.2670 | +0.0789 | — | 0.2403 | +0.0267 [-0.1462, +0.2124] | 0.4607 (3) | 0.4255 (47) | 0.6383 |
| dgx · 0028 | layers=8, views=4, updates=3200 | 2 | bce | production | pooled | 0.3168 | +0.0460 | — | 0.2948 | +0.0221 [-0.0762, +0.1286] | 0.4552 (7) | 0.4888 (89) | 0.5983 |
