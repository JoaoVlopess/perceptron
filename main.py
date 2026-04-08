import numpy as np
import matplotlib.pyplot as plt
from perceptron import perceptron


data = np.loadtxt('exemplo_emprestimo.csv', delimiter=',')


X_treino = data[:, :-1]
y_treino = data[:, -1]

modelo = perceptron(learning_rate=0.1, n_epochs=20)

modelo.fit(X_treino, y_treino)

plt.plot(modelo.errors)
plt.title('Evolução do Erro no Treinamento')
plt.xlabel('Época')
plt.ylabel('Total de Erros')
plt.grid(True)
plt.show()


predicoes = modelo.predict(X_treino)
print("Valores Reais:   ", y_treino.astype(int))
print("Predições:       ", predicoes)