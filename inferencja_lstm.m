
% Skrypt inferencyjny — wczytuje zapisany model LSTM i generuje trajektorię
% dla wskazanego lotu testowego. Predykcja prowadzona jest w pętli
% próbka-po-próbce (predictAndUpdateState), co odwzorowuje rzeczywisty
% tryb pracy systemu nawigacji inercyjnej w czasie rzeczywistym.
% Wyestymowane delty pozycji są całkowane metodą nawigacji zliczeniowej 
% (sumowanie małych przyrostów do wprowadzonego z góry punktu startowego)

clear; clc; close all;
warning('off', 'MATLAB:table:ModifiedAndSavedVarnames');


% wprowadzic swoją ścieżkę do plików
folder_glowny = 'C:\Users\erdfr\OneDrive\Documents\MATLAB\OSTATNIE PODEJSCIE';
folder_modele = fullfile(folder_glowny, 'Zapisane_Modele_LSTM');
plik_test = fullfile(folder_glowny, 'TEST21_SENDAI.txt');

R_ziemi = 6371000;
fs = 20;
dt = 1 / fs;

zmienne_xplane = {
    'Vtrue__ktas', 'x__VVI___fpm', 'pitch___deg', 'x_roll___deg', 'hding__true', ...
    'alpha___deg', 'x_beta___deg', 'x____Q_rad_s', 'x____P_rad_s', 'x____R_rad_s', ...
    'Gload_norml', 'Gload_axial', 'Gload__side', ...
    'x__lat___deg', 'x__lon___deg', 'x__alt_ftmsl'};

odciecie_poczatku = 100;
odciecie_konca    = 100;


% Wczytanie modelu
disp('Wybierz plik z modelem LSTM...');
[nazwa_modelu, sciezka_modelu] = uigetfile(fullfile(folder_modele, '*.mat'), 'Wybierz model');
if isequal(nazwa_modelu, 0)
    disp('Anulowano.'); return;
end
load(fullfile(sciezka_modelu, nazwa_modelu));
fprintf('Wczytano model: %s\n', nazwa_modelu);


% Przygotowanie danych testowych
disp('Wczytywanie lotu testowego...');
opts_test = detectImportOptions(plik_test);
opts_test.VariableNamingRule = 'preserve';
opts_test.SelectedVariableNames = zmienne_xplane;
dane_test = readtable(plik_test, opts_test);
if width(dane_test) > 16; dane_test(:, 17:end) = []; end

matrix_test = table2array(dane_test);
matrix_test = fillmissing(matrix_test, 'linear', 1);
matrix_test = fillmissing(matrix_test, 'nearest', 1);
if size(matrix_test, 1) > (odciecie_poczatku + odciecie_konca + 50)
    matrix_test = matrix_test(odciecie_poczatku+1 : end-odciecie_konca, :);
end

hdg_deg_test = matrix_test(:, 5);
X_test_raw = [matrix_test(:, 1:4), sind(hdg_deg_test), cosd(hdg_deg_test), matrix_test(:, 6:13)]';
Y_test_GPS = matrix_test(:, 14:16)';
num_steps = size(X_test_raw, 2);
fprintf('Liczba kroków: %d (%.1f min)\n', num_steps, num_steps * dt / 60);


% Predykcja w pętli z warmupem
% -----------------------------
% Stan wewnętrzny LSTM jest inicjalizowany zerami, co przez pierwsze kilka
% sekund daje błędne predykcje (sieć "nie wie" jeszcze, w jakiej fazie lotu
% się znajduje). Warmup to okres, w którym karmimy sieć danymi wejściowymi
% ale ignorujemy jej wyjście — pozwalamy jej zbudować właściwy stan ukryty.
% Po warmupie pierwsze sensowne predykcje delta trafiają do całkowania.

disp('Predykcja...');
warmup_steps = 20;

net = resetState(net);
YPred_norm = zeros(3, num_steps);

for t = 1:num_steps
    czujniki_norm = (X_test_raw(:, t) - mu_X) ./ sig_X;
    [net, delta_norm] = predictAndUpdateState(net, czujniki_norm);

    if t > warmup_steps
        YPred_norm(:, t) = delta_norm;
    end

    if mod(t, 1000) == 0
        fprintf('  %d / %d klatek\n', t, num_steps);
    end
end
fprintf('Predykcja zakończona (warmup: %d kroków).\n', warmup_steps);

YPred_Delta_Metry = (YPred_norm .* sig_Y(:)) + mu_Y(:);
dNorth_m = YPred_Delta_Metry(1, :);
dEast_m  = YPred_Delta_Metry(2, :);
dAlt_m   = YPred_Delta_Metry(3, :);


% Dead reckoning — całkowanie delt do pełnej trajektorii
% --------------------------------------------------------
% Punkt startowy całkowania to pozycja GPS w chwili zakończenia warmupu.
% Kroki warmupu są wypełniane prawdziwą pozycją GPS wyłącznie na potrzeby
% wizualizacji — nie uczestniczą w ocenie błędu.

YPred_Traj = zeros(3, num_steps);
for t = 1:warmup_steps
    YPred_Traj(:, t) = Y_test_GPS(:, t);
end

aktualne_lat    = Y_test_GPS(1, warmup_steps + 1);
aktualne_lon    = Y_test_GPS(2, warmup_steps + 1);
aktualne_alt_ft = Y_test_GPS(3, warmup_steps + 1);

for t = warmup_steps+1 : num_steps
    aktualne_lat    = aktualne_lat    + rad2deg(dNorth_m(t) / R_ziemi);
    aktualne_lon    = aktualne_lon    + rad2deg(dEast_m(t)  / (R_ziemi * cosd(aktualne_lat)));
    aktualne_alt_ft = aktualne_alt_ft + (dAlt_m(t) / 0.3048);
    YPred_Traj(:, t) = [aktualne_lat; aktualne_lon; aktualne_alt_ft];
end


% Obliczenia błędu - wykorzystano formułę Haversine
lat_p = Y_test_GPS(1, :);   lon_p = Y_test_GPS(2, :);   alt_p = Y_test_GPS(3, :);
lat_e = YPred_Traj(1, :);   lon_e = YPred_Traj(2, :);   alt_e = YPred_Traj(3, :);

czas_min = (0:num_steps-1) * dt / 60;
czas_lotu_min = czas_min(end);

dlat_krok = deg2rad(diff(lat_p));
dlon_krok = deg2rad(diff(lon_p));
a_krok = sin(dlat_krok/2).^2 + cos(deg2rad(lat_p(1:end-1))) .* cos(deg2rad(lat_p(2:end))) .* sin(dlon_krok/2).^2;
dystans_calkowity_km = [0, cumsum(R_ziemi * 2 * atan2(sqrt(a_krok), sqrt(1-a_krok)))] / 1000;

dlat_blad = deg2rad(lat_e - lat_p);
dlon_blad = deg2rad(lon_e - lon_p);
a_blad = sin(dlat_blad/2).^2 + cos(deg2rad(lat_p)) .* cos(deg2rad(lat_e)) .* sin(dlon_blad/2).^2;
blad_plaski_m = R_ziemi * 2 * atan2(sqrt(a_blad), sqrt(1-a_blad));
blad_wys_m = (alt_e - alt_p) * 0.3048;
blad_3D_m = sqrt(blad_plaski_m.^2 + blad_wys_m.^2);

fde_m = blad_3D_m(end);
dist_m = dystans_calkowity_km(end) * 1000;
fde_pct = (fde_m / dist_m) * 100;
max_err_m = max(blad_3D_m);
rmse_m = sqrt(mean(blad_3D_m.^2));

fprintf('\n========== WYNIKI ==========\n');
fprintf('Czas lotu:        %.1f min\n',  czas_lotu_min);
fprintf('Dystans:          %.1f km\n',   dystans_calkowity_km(end));
fprintf('FDE (końcowy):    %.1f m\n',    fde_m);
fprintf('FDE wzgledny:     %.3f %%\n',  fde_pct);
fprintf('Maksymalny błąd:  %.1f m\n',   max_err_m);
fprintf('RMSE:             %.1f m\n',   rmse_m);
fprintf('============================\n');


% Wykresy
disp('Rysowanie wykresów...');

% Przeliczenie na lokalny układ metryczny NE (dla czytelnych osi)
lat0 = lat_p(1);   lon0 = lon_p(1);

North_p = R_ziemi .* deg2rad(lat_p - lat0);
East_p = R_ziemi .* deg2rad(lon_p - lon0) .* cosd(lat0);
Alt_p = (alt_p - alt_p(1)) .* 0.3048;

North_e = R_ziemi .* deg2rad(lat_e - lat0);
East_e = R_ziemi .* deg2rad(lon_e - lon0) .* cosd(lat0);
Alt_e = (alt_e - alt_p(1)) .* 0.3048;

% Trajektoria 2D w lokalnym układzie metrycznym
figure('Name', 'Trajektoria 2D', 'Color', 'w');
hold on; grid on; axis equal;
plot(East_p/1000, North_p/1000, 'b-', 'LineWidth', 2.5, 'DisplayName', 'Ground Truth (GPS)');
plot(East_e/1000, North_e/1000, 'r--', 'LineWidth', 1.8, 'DisplayName', 'Estymata LSTM');
plot(East_p(1)/1000, North_p(1)/1000, 'go', 'MarkerSize', 10, 'MarkerFaceColor', 'g', 'DisplayName', 'Start');
plot(East_p(end)/1000, North_p(end)/1000, 'ks', 'MarkerSize', 10, 'MarkerFaceColor', 'k', 'DisplayName', 'Koniec');
xlabel('Przemieszczenie wschodnie [km]', 'FontSize', 11);
ylabel('Przemieszczenie północne [km]', 'FontSize', 11);
title('Trajektoria lotu 2D — układ lokalny NE', 'FontSize', 13);
legend('Location', 'best', 'FontSize', 10);
hold off;

% Trajektoria 3D
figure('Name', 'Trajektoria 3D', 'Position', [150 150 900 700], 'Color', 'w');
hold on; grid on;
plot3(East_p/1000, North_p/1000, Alt_p, 'b-', 'LineWidth', 2.5, 'DisplayName', 'Ground Truth (GPS)');
plot3(East_e/1000, North_e/1000, Alt_e, 'r--', 'LineWidth', 1.8, 'DisplayName', 'Estymata LSTM');
plot3(East_p(1)/1000,   North_p(1)/1000, Alt_p(1), 'go', 'MarkerSize', 10, 'MarkerFaceColor', 'g', 'DisplayName', 'Start');
plot3(East_p(end)/1000, North_p(end)/1000, Alt_p(end), 'ks', 'MarkerSize', 10, 'MarkerFaceColor', 'k', 'DisplayName', 'Koniec');
xlabel('Przemieszczenie wschodnie [km]','FontSize', 11);
ylabel('Przemieszczenie północne [km]', 'FontSize', 11);
zlabel('Wysokość względna [m]', 'FontSize', 11);
title('Trajektoria lotu 3D — układ lokalny NED', 'FontSize', 13);
legend('Location', 'best', 'FontSize', 10);
view(-45, 30);
set(gca, 'XGrid', 'on', 'YGrid', 'on', 'ZGrid', 'on');
hold off;

% Narastanie błędu pozycji w czasie
figure('Name', 'Błąd pozycji vs czas', 'Color', 'w', 'Position', [200 200 850 500]);
hold on; grid on;

plot(czas_min, blad_3D_m, 'r-',  'LineWidth', 2.5, 'DisplayName', 'Błąd 3D');
plot(czas_min, blad_plaski_m, 'b--', 'LineWidth', 1.8, 'DisplayName', 'Błąd poziomy (N/E)');
plot(czas_min, abs(blad_wys_m), 'm:',  'LineWidth', 1.8, 'DisplayName', 'Błąd wysokości');
area(czas_min, blad_3D_m, 'FaceColor', 'r', 'FaceAlpha', 0.08, 'EdgeColor', 'none', ...
    'HandleVisibility', 'off');

yline(rmse_m, 'k-.', 'LineWidth', 1.4, ...
    'Label', sprintf('RMSE = %.1f m', rmse_m), ...
    'LabelHorizontalAlignment', 'left', ...
    'LabelVerticalAlignment', 'bottom', ...
    'DisplayName', sprintf('RMSE = %.1f m', rmse_m));

if warmup_steps > 0
    xline(warmup_steps * dt / 60, 'g--', 'LineWidth', 1.2, ...
        'Label', 'Koniec warmupu', ...
        'LabelHorizontalAlignment', 'right', ...
        'LabelVerticalAlignment',   'top', ...
        'HandleVisibility', 'off');
end

plot(czas_min(1),   blad_3D_m(1),   'go', 'MarkerSize', 8, 'MarkerFaceColor', 'g', 'HandleVisibility', 'off');
plot(czas_min(end), blad_3D_m(end), 'ks', 'MarkerSize', 8, 'MarkerFaceColor', 'k', 'HandleVisibility', 'off');

title('Narastanie błędu pozycji w czasie lotu', 'FontSize', 13);
xlabel('Czas lotu [min]',       'FontSize', 11);
ylabel('Błąd estymacji [m]',    'FontSize', 11);
legend('Location', 'northwest', 'FontSize', 10);

tekst = sprintf([...
    'Czas lotu:       %6.1f min\n'  ...
    'Dystans:         %6.1f km\n'   ...
    'FDE końcowy:     %6.1f m\n'    ...
    'FDE względny:    %6.3f %%\n'   ...
    'Maks. błąd:      %6.1f m\n'    ...
    'RMSE:            %6.1f m'],     ...
    czas_lotu_min, dystans_calkowity_km(end), ...
    fde_m, fde_pct, max_err_m, rmse_m);
annotation('textbox', [0.61 0.12 0.30 0.38], ...
    'String', tekst, ...
    'FitBoxToText', 'on', ...
    'BackgroundColor', [0.95 0.95 0.95], ...
    'EdgeColor', 'black', ...
    'FontSize', 10, ...
    'FontName', 'Courier New');

hold off;
