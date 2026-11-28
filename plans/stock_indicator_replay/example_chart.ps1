param([Parameter(Mandatory=$true)][string]$Points, [Parameter(Mandatory=$true)][string]$OutputImage)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$chart = New-Object System.Windows.Forms.DataVisualization.Charting.Chart
$chart.Width=1150
$chart.Height=495
$chart.BackColor='White'
$area=$chart.ChartAreas.Add('Account')
$area.AxisX.MajorGrid.Enabled=$false
$area.AxisX.IntervalType='Months'
$area.AxisX.Interval=2
$area.AxisX.LabelStyle.Format='yyyy-MM'
$area.AxisX.Minimum=[datetime]::new(2025,11,28).ToOADate()
$area.AxisX.Maximum=[datetime]::new(2026,11,27).ToOADate()
$area.AxisY.LabelStyle.Format='0%'
$area.AxisY.MajorGrid.LineColor='Gainsboro'
$area.AxisY.Title='Cumulative return'
$legend=$chart.Legends.Add('Legend')
$legend.Docking='Top'
$legend.Alignment='Center'
$legend.Font=New-Object System.Drawing.Font('Segoe UI',11)
$series=@{}
foreach($item in @(@('stock','Stock price','#8793A4'),@('long_ma','MA60 + 10% stop','#08786D'),@('macd','MACD + 5% stop','#B55C22'))){
  $s=$chart.Series.Add($item[1]);$s.ChartType='Line';$s.XValueType='DateTime'
  $s.BorderWidth=3;$s.Color=[System.Drawing.ColorTranslator]::FromHtml($item[2])
  $series[$item[0]]=$s
}
Import-Csv -LiteralPath $Points | ForEach-Object {
  $d=[datetime]::ParseExact($_.date,'yyyy-MM-dd',[cultureinfo]::InvariantCulture)
  foreach($key in $series.Keys){
    $v=[double]::Parse($_.$key,[cultureinfo]::InvariantCulture)
    [void]$series[$key].Points.AddXY($d,$v)
  }
}
$title=$chart.Titles.Add('002290.SZ  |  Daily close signals, next-open execution')
$title.Font=New-Object System.Drawing.Font('Segoe UI',17,[System.Drawing.FontStyle]::Bold)
$chart.SaveImage($OutputImage,'Png')
$chart.Dispose()
