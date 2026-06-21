# Praca-Inzynierksa-Skrypty

# Repozytorium zawiera wszystkie wyagane pliki do trenowania i tesowania (inferencja) sieci.

# Dane do pobrania:
https://drive.google.com/drive/folders/103BwqXw0Q7pNj2THF9ixrzNVsxlxDcTY?usp=drive_link

# W folderze Dane są loty treningowe dodatkowo zawarte są loty walidacyjne i testowe odpowiednio nazwane


# W pliku trening_lstm zawarto plik w którym możliwe jest trenowanie sieci, wybór hiperparametrów i architektury a także parametrów takich jak długość i skok okna w algorytmie okna przesuwnego wykorzystanego do podziału lotów na równe sekwencje.

# W pliku inferencja_lstm zawarto skrypt matlab wykorzystany do testowania sieci. Po kompilacji należy wybrać wybrany wytrenowany model znajdujący się w folderze w specjalnym folderze. W skrypcie zawarta jest funkcja rysująca wykresy oraz obliczająca błędy pozwalając na ocenę lotów testowych.
