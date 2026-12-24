# Stroomprijs NL: 7 dagen vooruit

Voorspelt de Nederlandse day-aheadprijs (EPEX) per uur, 1 tot 7 dagen na de laatst bekende dag. Een GitHub-workflow ververst alles acht keer per dag en zet het op een webpagina.

## Online zetten (computer, ongeveer 15 minuten)

1. Maak op github.com een **openbare** repository, bijvoorbeeld `stroomprijs`.
2. Pak de zip uit. Kies in de repository **Add file > Upload files** en sleep de inhoud van de map erin. Klik op **Commit changes**.
4. Ga naar **Settings > Pages** en kies bij Source **GitHub Actions**.
5. Ga naar **Actions > Voorspelling bijwerken > Run workflow**. De eerste keer haalt hij bijna drie jaar data op en draait hij de backtest. Reken op een half uur of langer.
6. Je pagina staat op `https://antoingeurts.github.io/Epexvoorspeller/`.

## Op je telefoon

- **iPhone:** open de pagina in Safari, tik op Deel en kies **Zet op beginscherm**.
- **Android:** open de pagina in Chrome, tik op het menu en kies **Toevoegen aan startscherm**.
- **Pushbericht bij nieuwe prijzen (optioneel):** installeer de app ntfy en abonneer je op een zelfbedachte, moeilijk te raden naam. Zet die naam in GitHub onder **Settings > Secrets and variables > Actions** als secret `NTFY_TOPIC`. Wie de naam kent, kan meelezen.

## Jouw all-in prijs

Open bovenaan het dashboard **Jouw tarief** en vul de opslag van je leverancier in. De rekensom is (beursprijs + opslag + energiebelasting) x 1,21. Is je opslag al inclusief btw, vink dat dan aan. De energiebelasting staat ingevuld voor verbruik tot 10.000 kWh per jaar: 9,161 ct in 2026 en 8,802 ct vanaf 2027, zonder btw. Pas het bedrag elk jaar aan. Je invoer blijft op je eigen toestel. Backtest en pushberichten gebruiken de kale beursprijs.

## Verversen aanpassen

De tijden staan in `.github/workflows/update.yml`, in Nederlandse tijd: 06:17, 10:17, elk uur van 13:10 t/m 17:10, en 20:17. Voeg regels toe of haal ze weg. GitHub start geplande taken soms later, of slaat er een over. Tussendoor kun je altijd zelf op **Run workflow** tikken.

## Backtest

- Draait automatisch elke week over de laatste 180 dagen. Zelf starten: **Run workflow** en vul een aantal dagen in, bijvoorbeeld 365.
- Het model traint alleen op het verleden, voorspelt 7 dagen, schuift op en leert elke 30 dagen opnieuw.
- Als weer gebruikt de backtest wat destijds *voorspeld* werd, niet wat het werd. Voor dag 7 is die verwachting maximaal een halve dag te vers, omdat het archief niet verder teruggaat.
- `docs/backtest.csv` bevat elke regel. `data/logboek.csv` bewaart de echte voorspellingen; die score is de eerlijkste.

## Zelf draaien

    pip install -r requirements.txt
    python run.py                  # normale verversing
    python run.py --backtest 365   # met nieuwe backtest
    python run.py --demo           # verzonnen data, geen internet nodig
    python -m http.server -d docs  # bekijk op http://localhost:8000

Op een Raspberry Pi of server, met cron:

    10 6,10,13-17,20 * * * cd /pad/naar/epex-nl && python3 run.py >> run.log 2>&1

## Hoe het model werkt

De backtest vergelijkt vier rekenwijzen en gebruikt de beste: vaste uitslagen, meeschalen met het prijsniveau, meeschalen met de kosten van een gascentrale, en dat laatste plus het weer in zeven gebieden in Europa. Drie gradient-boostingmodellen (onderkant, midden, bovenkant) voorspellen het verschil met het gemiddelde prijsniveau van de laatste 7 dagen. Invoer: uur, weekdag, feestdagen in NL en Duitsland, seizoen, recente prijzen, en wind, zon en temperatuur op vier plekken in Nederland, op zee en in Duitsland. De band is met de backtest bijgesteld zodat ongeveer 80% van de uren erin hoort te vallen.

## Gas en schaarste

- **Gasprijs:** dagprijs van Trading Hub Europe, de Duitse gashandelsplaats. Die volgt de Nederlandse TTF op korte afstand en is zonder sleutel op te vragen. Investing.com verbiedt hergebruik van zijn koersen.
- **Kosten gascentrale:** gasprijs / 50% rendement + 30 euro per MWh voor CO2. Die twee getallen zijn aannames, boven in `model.py` aan te passen.
- **Piekwaarschuwing:** de kans dat minstens een uur duurder wordt dan 2,5 keer die kosten. Vanaf 30% verschijnt een melding. De backtest telt hoeveel pieken gezien zijn en hoe vaak het vals alarm was.

- **Weer in Europa:** de historie komt in stukjes binnen vanwege de daglimiet van Open-Meteo. Zodra die compleet is, test de backtest vanzelf of het helpt en schakelt alleen over als de fout daalt.

## Beperkingen

- Storingen, kabeluitval en plotselinge gasprijssprongen ziet het model niet aankomen. Gasvoorraden en de beschikbaarheid van centrales kent het niet.
- De markt werkt met kwartieren; dit model toont uurgemiddelden.
- Vaste leveringskosten, netbeheerkosten en de jaarlijkse vermindering energiebelasting zitten niet in de prijs.
- Open-Meteo is alleen gratis voor niet-commercieel gebruik.

Ligt Energy-Charts eruit, dan komen de prijzen rechtstreeks van SMARD. Vallen de gas- of buurlandbronnen weg, dan rekent het model tijdelijk zonder verder.

Bronnen: Energy-Charts / Bundesnetzagentur | SMARD.de (CC BY 4.0) Trading Hub Europe en Open-Meteo (CC BY 4.0).
