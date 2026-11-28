param([Parameter(Mandatory=$true)][string]$Points,[Parameter(Mandatory=$true)][string]$OutputImage,[switch]$Broker)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$chart=New-Object System.Windows.Forms.DataVisualization.Charting.Chart
$chart.Width=1180
$chart.Height=540
$chart.BackColor='White'
$area=$chart.ChartAreas.Add('Nav')
$area.AxisX.MajorGrid.Enabled=$false
$area.AxisX.IntervalType='Years'
$area.AxisX.Interval=1
$area.AxisX.LabelStyle.Format='yyyy'
$area.AxisX.Minimum=[datetime]::new(2021,12,31).ToOADate()
$area.AxisX.Maximum=[datetime]::new(2026,12,31).ToOADate()
if ($Broker) {
    $area.AxisX.IntervalType='Months'
    $area.AxisX.Interval=2
    $area.AxisX.LabelStyle.Format='yyyy-MM'
    $area.AxisX.Minimum=[datetime]::new(2025,11,28).ToOADate()
    $area.AxisX.Maximum=[datetime]::new(2026,11,27).ToOADate()
}
$area.AxisY.LabelStyle.Format='0%'
$area.AxisY.MajorGrid.LineColor='Gainsboro'
$area.AxisY.Title='累计收益'
$area.AxisY.TitleFont=New-Object System.Drawing.Font('Microsoft YaHei UI',10)
$legend=$chart.Legends.Add('Policies')
$legend.Docking='Top'
$legend.Alignment='Center'
$legend.Font=New-Object System.Drawing.Font('Microsoft YaHei UI',10)
$legend.TextWrapThreshold=100
$lines=@{}
$labels=@(@('passive','低波动 5 股季度持有','#995016'),@('weekly','低波动＋MACD（每周限买一次）','#007773'),@('ma60','低波动＋60 日均线','#486B9D'),@('index','沪深 300 价格指数','#979797'))
if ($Broker) {$labels=@(@('entry_10','买入成本止损','#74869B'),@('close_peak','收盘高点回撤退出','#007773'),@('visible','招商截图可读区段与期末值','#BF432C'))}
foreach($item in $labels){
    $s=$chart.Series.Add($item[1]);$s.ChartType='Line';$s.XValueType='DateTime';$s.BorderWidth=3
    $s.Color=[System.Drawing.ColorTranslator]::FromHtml($item[2])
    if (!$Broker) {[void]$s.Points.AddXY([datetime]::new(2021,12,31),0.)}
    if ($item[0] -eq 'visible') {$s.ChartType='Point';$s.MarkerStyle='Circle';$s.MarkerSize=4}
    $lines[$item[0]]=$s
}
Import-Csv -LiteralPath $Points | ForEach-Object {
    $d=[datetime]::ParseExact($_.date,'yyyy-MM-dd',[cultureinfo]::InvariantCulture)
    foreach($key in $lines.Keys){
        if ([string]::IsNullOrWhiteSpace($_.$key)) {continue}
        $v=[double]::Parse($_.$key,[cultureinfo]::InvariantCulture)
        [void]$lines[$key].Points.AddXY($d,$v)
    }
}
$divider=New-Object System.Windows.Forms.DataVisualization.Charting.StripLine
$divider.IntervalOffset=[datetime]::new(2026,1,1).ToOADate();$divider.BorderColor='Gray';$divider.BorderDashStyle='Dash';$divider.BorderWidth=1
if (!$Broker) {$area.AxisX.StripLines.Add($divider)}
$heading=if ($Broker) {'禾盛新材 60 日均线的两种 10% 退出规则'} else {'低波动选股后的账户累计收益'}
$title=$chart.Titles.Add($heading)
$title.Font=New-Object System.Drawing.Font('Microsoft YaHei UI',17,[System.Drawing.FontStyle]::Bold)
$chart.SaveImage($OutputImage,'Png')
$chart.Dispose()
