Held-out wrap w062 of PHerc. 1447: 256 frames of 1 cm (stride 256). Sets by the baseline argus letter score: no letters (baseline <= 0) 132, letters (baseline >= 0.10) 26, all 256

### no letters (baseline <= 0)

| Map | letter score, fold B (never trained with) | fold A | fold B on depth-reversed input | agreement with tequila | with ink9um | with baseline argus | ink share |
|---|---|---|---|---|---|---|---|
| argus | -0.058 | -0.063 | -0.001 | 0.331 | 0.239 |  | 0.074 |
| lr4reinforce0_050 | -0.030 | -0.027 |  | 0.320 | 0.219 | +0.915 | 0.117 |
| lr4reinforce0_100 | -0.014 | -0.012 |  | 0.298 | 0.210 | +0.838 | 0.108 |
| lr4reinforce0_150 | +0.001 | +0.003 | +0.011 | 0.304 | 0.213 | +0.779 | 0.151 |
| lr4extend0_050 | -0.031 | -0.028 |  | 0.330 | 0.221 | +0.894 | 0.150 |
| lr4extend0_100 | -0.004 | -0.004 |  | 0.322 | 0.215 | +0.803 | 0.168 |
| lr4extend0_150 | +0.004 | +0.002 | +0.018 | 0.304 | 0.207 | +0.755 | 0.158 |
| lr4null0_050 | -0.021 | -0.019 |  | 0.337 | 0.226 | +0.885 | 0.160 |
| lr4null0_100 | +0.007 | +0.015 |  | 0.322 | 0.217 | +0.781 | 0.175 |
| lr4null0_150 | +0.027 | +0.018 | +0.003 | 0.298 | 0.213 | +0.706 | 0.173 |

### letters (baseline >= 0.10)

| Map | letter score, fold B (never trained with) | fold A | fold B on depth-reversed input | agreement with tequila | with ink9um | with baseline argus | ink share |
|---|---|---|---|---|---|---|---|
| argus | +0.120 | +0.145 | -0.014 | 0.433 | 0.385 |  | 0.119 |
| lr4reinforce0_050 | +0.119 | +0.134 |  | 0.418 | 0.347 | +0.931 | 0.161 |
| lr4reinforce0_100 | +0.111 | +0.119 |  | 0.401 | 0.341 | +0.870 | 0.149 |
| lr4reinforce0_150 | +0.112 | +0.123 | +0.034 | 0.391 | 0.319 | +0.814 | 0.192 |
| lr4extend0_050 | +0.114 | +0.129 |  | 0.418 | 0.340 | +0.916 | 0.189 |
| lr4extend0_100 | +0.106 | +0.118 |  | 0.407 | 0.325 | +0.837 | 0.203 |
| lr4extend0_150 | +0.108 | +0.109 | +0.023 | 0.395 | 0.319 | +0.798 | 0.195 |
| lr4null0_050 | +0.115 | +0.127 |  | 0.422 | 0.342 | +0.900 | 0.202 |
| lr4null0_100 | +0.109 | +0.125 |  | 0.405 | 0.327 | +0.817 | 0.206 |
| lr4null0_150 | +0.114 | +0.120 | -0.009 | 0.383 | 0.318 | +0.748 | 0.206 |

### all

| Map | letter score, fold B (never trained with) | fold A | fold B on depth-reversed input | agreement with tequila | with ink9um | with baseline argus | ink share |
|---|---|---|---|---|---|---|---|
| argus | -0.003 | -0.001 | -0.002 | 0.358 | 0.279 |  | 0.091 |
| lr4reinforce0_050 | +0.016 | +0.022 |  | 0.346 | 0.256 | +0.920 | 0.135 |
| lr4reinforce0_100 | +0.021 | +0.025 |  | 0.325 | 0.247 | +0.848 | 0.125 |
| lr4reinforce0_150 | +0.031 | +0.034 | +0.014 | 0.326 | 0.244 | +0.789 | 0.169 |
| lr4extend0_050 | +0.012 | +0.020 |  | 0.353 | 0.255 | +0.901 | 0.168 |
| lr4extend0_100 | +0.023 | +0.028 |  | 0.343 | 0.248 | +0.813 | 0.185 |
| lr4extend0_150 | +0.028 | +0.028 | +0.014 | 0.326 | 0.240 | +0.766 | 0.175 |
| lr4null0_050 | +0.020 | +0.025 |  | 0.359 | 0.260 | +0.890 | 0.180 |
| lr4null0_100 | +0.034 | +0.041 |  | 0.343 | 0.250 | +0.792 | 0.191 |
| lr4null0_150 | +0.045 | +0.040 | +0.005 | 0.320 | 0.245 | +0.719 | 0.190 |

