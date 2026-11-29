param([Parameter(Mandatory=$true)][string]$Curve,[Parameter(Mandatory=$true)][string]$OutputImage)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$chart=New-Object System.Windows.Forms.DataVisualization.Charting.Chart
$chart.Width=1180
$chart.Height=510
$chart.BackColor='White'
$area=$chart.ChartAreas.Add('Nav')
$area.AxisX.MajorGrid.Enabled=$false
$area.AxisX.IntervalType='Years'
$area.AxisX.Interval=1
$area.AxisX.LabelStyle.Format='yyyy'
$area.AxisX.Minimum=[datetime]::new(2021,12,31).ToOADate()
$area.AxisX.Maximum=[datetime]::new(2026,12,31).ToOADate()
$area.AxisY.LabelStyle.Format='0%'
$area.AxisY.MajorGrid.LineColor='Gainsboro'
$legend=$chart.Legends.Add('Policies')
$legend.Docking='Top'
$legend.Alignment='Center'
$legend.Font=New-Object System.Drawing.Font('Microsoft YaHei UI',10)
$legend.TextWrapThreshold=100
$lines=@{}
foreach($item in @(@('baseline/weekly/10','固定低波动排序','#007773'),@('ridge20/weekly/10','岭回归排序','#A24A26'),@('tree/weekly/10','浅层树排序','#56638F'))){
 $series=$chart.Series.Add($item[1]);$series.ChartType='Line';$series.XValueType='DateTime';$series.BorderWidth=3
 $series.Color=[System.Drawing.ColorTranslator]::FromHtml($item[2])
 [void]$series.Points.AddXY([datetime]::new(2021,12,31),0.)
 $lines[$item[0]]=$series
}
Import-Csv -LiteralPath $Curve | ForEach-Object {
 if ($lines.ContainsKey($_.policy)) {
   $d=[datetime]::ParseExact($_.date,'yyyy-MM-dd',[cultureinfo]::InvariantCulture)
   $v=[double]::Parse($_.nav,[cultureinfo]::InvariantCulture)/100000-1
   [void]$lines[$_.policy].Points.AddXY($d,$v)
 }
}
$divider=New-Object System.Windows.Forms.DataVisualization.Charting.StripLine
$divider.IntervalOffset=[datetime]::new(2026,1,1).ToOADate();$divider.BorderColor='Gray';$divider.BorderDashStyle='Dash';$divider.BorderWidth=1
$area.AxisX.StripLines.Add($divider)
$title=$chart.Titles.Add('同一批 MACD 买点，更换排序后的账户累计收益')
$title.Font=New-Object System.Drawing.Font('Microsoft YaHei UI',16,[System.Drawing.FontStyle]::Bold)
$chart.SaveImage($OutputImage,'Png')
$chart.Dispose()
