Offline use of Bootstrap and Chart.js
-------------------------------------
The pages load Bootstrap 5.3.3 (CSS) and Chart.js 4.4.4 from the jsDelivr CDN. If the CDN cannot be reached, the pages
automatically look for these local copies instead (PowerShell, run from the project folder):

  cd backend\static\vendor
  Invoke-WebRequest https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css -OutFile bootstrap.min.css
  Invoke-WebRequest https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js -OutFile chart.umd.min.js

The Case Report page does not need Chart.js (its charts are drawn with HTML/CSS), so it also works without internet access
apart from the Bootstrap styling.
