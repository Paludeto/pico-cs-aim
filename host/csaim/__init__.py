"""Porte do assistente de mira para o Counter-Strike 1.6 offline (Xash3D FWGS).

Reaproveita o controlador em malha fechada do projeto sem tocar no firmware nem
no motor do jogo: a deteccao por visao roda no PC, o erro (em pixels, relativo
ao centro da tela) vai para a Pico pelo mesmo protocolo CDC do `tracker`, e o
PID de 1 kHz no RP2040 gira a mira ate o alvo no centro.
"""
