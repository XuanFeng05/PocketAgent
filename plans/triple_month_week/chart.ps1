param([Parameter(Mandatory=$true)][string]$Curves, [Parameter(Mandatory=$true)][string]$OutputImage)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$chart = New-Object System.Windows.Forms.DataVisualization.Charting.Chart
$chart.Width = 1200
$chart.Height = 540
$chart.BackColor = 'White'
$area = $chart.ChartAreas.Add('NAV')
$area.AxisX.MajorGrid.Enabled = $false
$area.AxisX.IntervalType = 'Years'
$area.AxisX.Interval = 1
$area.AxisX.LabelStyle.Format = 'yyyy'
$area.AxisX.Minimum = [datetime]::new(2021,12,31).ToOADate()
$area.AxisX.Maximum = [datetime]::new(2026,12,31).ToOADate()
$area.AxisY.Title = 'NAV (initial = 1.00)'
$area.AxisY.LabelStyle.Format = '0.0'
$area.AxisY.MajorGrid.LineColor = 'Gainsboro'
$area.AxisY.IsStartedFromZero = $false
$area.AxisY.Minimum = 0.4
$area.AxisY.Interval = 0.2
$legend = $chart.Legends.Add('Rules')
$legend.Docking = 'Top'
$legend.Alignment = 'Center'
$legend.Font = New-Object System.Drawing.Font('Segoe UI',11)
$byRule = @{}
foreach ($info in @(@('daily_full','Weekly trend / daily pullback','#697786'),@('month_full','Monthly trend / weekly pullback','#007A79'))) {
    $series = $chart.Series.Add($info[1])
    $series.ChartType = 'Line'
    $series.XValueType = 'DateTime'
    $series.BorderWidth = 3
    $series.Color = [System.Drawing.ColorTranslator]::FromHtml($info[2])
    [void]$series.Points.AddXY([datetime]::new(2021,12,31),1.0)
    $byRule[$info[0]] = $series
}
Import-Csv -LiteralPath $Curves | ForEach-Object {
    if ($_.bps -eq '10' -and $_.stress -eq '0' -and $byRule.ContainsKey($_.strategy)) {
        $d = [datetime]::ParseExact($_.date,'yyyy-MM-dd',[cultureinfo]::InvariantCulture)
        $value = [double]::Parse($_.nav,[cultureinfo]::InvariantCulture)
        [void]$byRule[$_.strategy].Points.AddXY($d,$value)
    }
}
$title = $chart.Titles.Add('Triple Screen | Account value at each daily close')
$title.Font = New-Object System.Drawing.Font('Segoe UI',17,[System.Drawing.FontStyle]::Bold)
$divider = New-Object System.Windows.Forms.DataVisualization.Charting.StripLine
$divider.IntervalOffset = [datetime]::new(2026,1,1).ToOADate()
$divider.BorderColor = 'Gray'
$divider.BorderDashStyle = 'Dash'
$divider.BorderWidth = 1
$area.AxisX.StripLines.Add($divider)
$chart.SaveImage($OutputImage,'Png')
$chart.Dispose()
